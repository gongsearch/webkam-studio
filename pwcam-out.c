// SPDX-FileCopyrightText: 2026 The WebKam Studio authors
// SPDX-License-Identifier: GPL-3.0-or-later
/*
 * pwcam-out - a PipeWire camera node (Video/Source) fed with frames on stdin.
 *
 * Unlike GStreamer's pipewiresink, the node offers a whole list of resolutions and lets the
 * application choose. The choice and the stream state are reported on stdout, so the producer
 * (webkam_studio.py) can switch the camera mode and only work while someone is watching:
 *
 *   FORMAT <width> <height> <fps>     an application picked this format
 *   STATE <state>                     unconnected | connecting | paused | streaming | error
 *
 * stdin carries frames: a 16-byte header { 'SCF1', width, height, size } (little-endian u32)
 * followed by <size> bytes of YUY2. Frames whose size does not match the negotiated format are
 * dropped. The node ends when stdin is closed.
 *
 * Build: cc -O2 -o pwcam-out pwcam-out.c $(pkg-config --cflags --libs libpipewire-0.3)
 * Usage: pwcam-out <node.name> <description> 1280x720@30 640x360@30 ...   (first = preferred)
 */
#include <errno.h>
#include <stdarg.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <spa/param/video/format-utils.h>
#include <spa/param/buffers.h>
#include <spa/buffer/meta.h>
#include <spa/utils/result.h>
#include <pipewire/pipewire.h>

#define MAGIC 0x31464353u /* "SCF1" */
#define MAX_MODES 32

struct mode { uint32_t w, h, fps; };

struct data {
	struct pw_thread_loop *loop;
	struct pw_stream *stream;
	struct spa_hook listener;

	struct mode modes[MAX_MODES];
	int n_modes;

	pthread_mutex_t lock;
	uint32_t fmt_w, fmt_h, stride;   /* negotiated, under lock */
	uint8_t *frame;                  /* latest frame from stdin, under lock */
	uint32_t frame_w, frame_h, frame_size;
	size_t frame_cap;
	uint64_t seq;
	volatile int closing;            /* set before the stream is destroyed on purpose */
};

#define MAX_FRAME_BYTES (64u << 20)      /* 4K YUY2 is 16 MB: anything larger is a broken stream */

static void say(const char *fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	vfprintf(stdout, fmt, ap);
	va_end(ap);
	fflush(stdout);
}

static void on_process(void *userdata)
{
	struct data *d = userdata;
	struct pw_buffer *b = pw_stream_dequeue_buffer(d->stream);
	if (b == NULL) {
		if (getenv("PWCAM_DEBUG")) fprintf(stderr, "pwcam-out: no buffer\n");
		return;
	}
	struct spa_buffer *buf = b->buffer;
	struct spa_data *sd = &buf->datas[0];
	if (sd->data == NULL) {
		pw_stream_queue_buffer(d->stream, b);
		return;
	}
	uint32_t size = 0;
	pthread_mutex_lock(&d->lock);
	uint32_t need = d->stride * d->fmt_h;
	if (d->frame && d->frame_w == d->fmt_w && d->frame_h == d->fmt_h && d->frame_size == need
	    && need <= sd->maxsize) {
		memcpy(sd->data, d->frame, need);
		size = need;
	} else if (need && need <= sd->maxsize) {
		/* nothing usable yet (format just changed): black YUY2 */
		uint8_t *p = sd->data;
		for (uint32_t i = 0; i + 1 < need; i += 2) { p[i] = 16; p[i + 1] = 128; }
		size = need;
	}
	uint32_t stride = d->stride;
	pthread_mutex_unlock(&d->lock);

	struct spa_meta_header *h = spa_buffer_find_meta_data(buf, SPA_META_Header, sizeof(*h));
	if (h) {
		struct timespec ts;
		clock_gettime(CLOCK_MONOTONIC, &ts);
		h->pts = SPA_TIMESPEC_TO_NSEC(&ts);
		h->flags = 0;
		h->seq = d->seq++;
		h->dts_offset = 0;
	}
	sd->chunk->offset = 0;
	sd->chunk->size = size;
	sd->chunk->stride = stride;
	if (getenv("PWCAM_DEBUG") && d->seq % 30 == 1)
		fprintf(stderr, "pwcam-out: process seq %lu size %u maxsize %u type %u\n",
			(unsigned long)d->seq, size, sd->maxsize, sd->type);
	pw_stream_queue_buffer(d->stream, b);
}

static void on_state_changed(void *userdata, enum pw_stream_state old,
			     enum pw_stream_state state, const char *error)
{
	struct data *d = userdata;
	say("STATE %s\n", pw_stream_state_as_string(state));
	if (state == PW_STREAM_STATE_ERROR && error)
		fprintf(stderr, "pwcam-out: %s\n", error);
	/* connection to PipeWire lost (e.g. PipeWire restarted): the node is gone for good - exit,
	   so the parent notices and builds a new virtual camera */
	if (state == PW_STREAM_STATE_UNCONNECTED && old != PW_STREAM_STATE_UNCONNECTED && !d->closing) {
		fprintf(stderr, "pwcam-out: disconnected from PipeWire\n");
		_exit(4);
	}
}

static void on_param_changed(void *userdata, uint32_t id, const struct spa_pod *param)
{
	struct data *d = userdata;
	if (id != SPA_PARAM_Format || param == NULL)
		return;
	struct spa_video_info_raw info;
	if (spa_format_video_raw_parse(param, &info) < 0)
		return;
	uint32_t w = info.size.width, h = info.size.height;
	uint32_t stride = w * 2, size = stride * h;

	pthread_mutex_lock(&d->lock);
	d->fmt_w = w; d->fmt_h = h; d->stride = stride;
	pthread_mutex_unlock(&d->lock);

	uint8_t buffer[1024];
	struct spa_pod_builder b = SPA_POD_BUILDER_INIT(buffer, sizeof(buffer));
	const struct spa_pod *params[2];
	params[0] = spa_pod_builder_add_object(&b,
		SPA_TYPE_OBJECT_ParamBuffers, SPA_PARAM_Buffers,
		SPA_PARAM_BUFFERS_buffers, SPA_POD_CHOICE_RANGE_Int(4, 2, 8),
		SPA_PARAM_BUFFERS_blocks, SPA_POD_Int(1),
		SPA_PARAM_BUFFERS_size, SPA_POD_Int(size),
		SPA_PARAM_BUFFERS_stride, SPA_POD_Int(stride),
		SPA_PARAM_BUFFERS_dataType, SPA_POD_CHOICE_FLAGS_Int((1 << SPA_DATA_MemFd) | (1 << SPA_DATA_MemPtr)));
	params[1] = spa_pod_builder_add_object(&b,
		SPA_TYPE_OBJECT_ParamMeta, SPA_PARAM_Meta,
		SPA_PARAM_META_type, SPA_POD_Id(SPA_META_Header),
		SPA_PARAM_META_size, SPA_POD_Int(sizeof(struct spa_meta_header)));
	pw_stream_update_params(d->stream, params, 2);

	uint32_t fps = info.framerate.denom ? info.framerate.num / info.framerate.denom : 0;
	say("FORMAT %u %u %u\n", w, h, fps);
}

static const struct pw_stream_events stream_events = {
	PW_VERSION_STREAM_EVENTS,
	.process = on_process,
	.state_changed = on_state_changed,
	.param_changed = on_param_changed,
};

static int read_full(void *buf, size_t n)
{
	uint8_t *p = buf;
	while (n) {
		ssize_t r = read(0, p, n);
		if (r == 0)
			return 0;
		if (r < 0) {
			if (errno == EINTR)
				continue;
			return -1;
		}
		p += r; n -= (size_t)r;
	}
	return 1;
}

int main(int argc, char *argv[])
{
	struct data d = { 0 };
	if (argc < 4) {
		fprintf(stderr, "usage: %s <node.name> <description> WxH@fps [WxH@fps ...]\n", argv[0]);
		return 2;
	}
	for (int i = 3; i < argc && d.n_modes < MAX_MODES; i++) {
		struct mode m;
		if (sscanf(argv[i], "%ux%u@%u", &m.w, &m.h, &m.fps) == 3 && m.w && m.h && m.fps)
			d.modes[d.n_modes++] = m;
	}
	if (d.n_modes == 0) {
		fprintf(stderr, "pwcam-out: no valid modes\n");
		return 2;
	}
	pthread_mutex_init(&d.lock, NULL);
	pw_init(&argc, &argv);

	d.loop = pw_thread_loop_new("pwcam-out", NULL);
	if (!d.loop) {
		fprintf(stderr, "pwcam-out: cannot create the PipeWire loop\n");
		return 1;
	}
	struct pw_properties *props = pw_properties_new(
		PW_KEY_MEDIA_TYPE, "Video",
		PW_KEY_MEDIA_CATEGORY, "Capture",
		PW_KEY_MEDIA_ROLE, "Camera",
		PW_KEY_MEDIA_CLASS, "Video/Source",
		PW_KEY_NODE_NAME, argv[1],
		PW_KEY_NODE_DESCRIPTION, argv[2],
		NULL);
	d.stream = pw_stream_new_simple(pw_thread_loop_get_loop(d.loop), argv[1], props,
					&stream_events, &d);
	if (!d.stream) {
		fprintf(stderr, "pwcam-out: cannot create the stream (is PipeWire running?)\n");
		return 1;
	}

	uint8_t buffer[8192];
	struct spa_pod_builder b = SPA_POD_BUILDER_INIT(buffer, sizeof(buffer));
	const struct spa_pod *params[MAX_MODES];
	for (int i = 0; i < d.n_modes; i++) {
		struct mode *m = &d.modes[i];
		params[i] = spa_pod_builder_add_object(&b,
			SPA_TYPE_OBJECT_Format, SPA_PARAM_EnumFormat,
			SPA_FORMAT_mediaType, SPA_POD_Id(SPA_MEDIA_TYPE_video),
			SPA_FORMAT_mediaSubtype, SPA_POD_Id(SPA_MEDIA_SUBTYPE_raw),
			SPA_FORMAT_VIDEO_format, SPA_POD_Id(SPA_VIDEO_FORMAT_YUY2),
			SPA_FORMAT_VIDEO_size, SPA_POD_Rectangle(&SPA_RECTANGLE(m->w, m->h)),
			SPA_FORMAT_VIDEO_framerate, SPA_POD_Fraction(&SPA_FRACTION(m->fps, 1)));
	}
	pw_thread_loop_lock(d.loop);
	pw_thread_loop_start(d.loop);
	int res = pw_stream_connect(d.stream, PW_DIRECTION_OUTPUT, PW_ID_ANY,
				    PW_STREAM_FLAG_DRIVER | PW_STREAM_FLAG_MAP_BUFFERS,
				    params, d.n_modes);
	pw_thread_loop_unlock(d.loop);
	if (res < 0) {
		fprintf(stderr, "pwcam-out: connect failed: %s\n", spa_strerror(res));
		return 1;
	}

	/* stdin -> latest frame; each new frame drives one graph cycle */
	uint8_t *in = NULL;
	size_t in_cap = 0;
	for (;;) {
		uint32_t hdr[4];
		if (read_full(hdr, sizeof(hdr)) <= 0)
			break;
		if (hdr[0] != MAGIC || hdr[3] == 0 || hdr[3] > MAX_FRAME_BYTES) {
			fprintf(stderr, "pwcam-out: bad frame header\n");
			break;
		}
		if (hdr[3] > in_cap) {
			free(in);
			in_cap = hdr[3];
			in = malloc(in_cap);
			if (!in)
				break;
		}
		if (read_full(in, hdr[3]) <= 0)
			break;
		/* swap buffers: the previous frame's memory is reused for the next read */
		pthread_mutex_lock(&d.lock);
		uint8_t *old = d.frame;
		size_t old_cap = d.frame_cap;
		d.frame = in; d.frame_cap = in_cap;
		d.frame_w = hdr[1]; d.frame_h = hdr[2]; d.frame_size = hdr[3];
		pthread_mutex_unlock(&d.lock);
		in = old;
		in_cap = old ? old_cap : 0;
		pw_thread_loop_lock(d.loop);
		pw_stream_trigger_process(d.stream);
		pw_thread_loop_unlock(d.loop);
	}

	d.closing = 1;
	pw_thread_loop_lock(d.loop);
	pw_stream_destroy(d.stream);
	pw_thread_loop_unlock(d.loop);
	pw_thread_loop_stop(d.loop);
	pw_thread_loop_destroy(d.loop);
	pw_deinit();
	free(in);
	free(d.frame);
	return 0;
}
