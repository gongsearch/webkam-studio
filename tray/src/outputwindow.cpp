// SPDX-FileCopyrightText: 2026 The WebKam Studio authors
// SPDX-License-Identifier: GPL-3.0-or-later
#include "outputwindow.h"
#include "client.h"

#include <QCloseEvent>
#include <QDateTime>
#include <QFileInfo>
#include <QJsonObject>
#include <QMouseEvent>
#include <QPainter>
#include <QTimer>

#include <algorithm>
#include <cstring>
#include <sys/stat.h>
#include <unistd.h>

namespace
{
QString shmPath()
{
    // the same place the service writes to: the private runtime directory if there is one
    const QByteArray run = qgetenv("XDG_RUNTIME_DIR");
    if (!run.isEmpty()) {
        return QString::fromLocal8Bit(run) + QStringLiteral("/webkam-studio-window");
    }
    return QStringLiteral("/dev/shm/webkam-studio-window-%1").arg(getuid());
}
} // namespace

OutputWindow::OutputWindow(WebKamClient *client, QWidget *parent)
    : QWidget(parent)
    , m_client(client)
    , m_poll(new QTimer(this))
    , m_watch(new QTimer(this))
{
    setWindowTitle(QStringLiteral("WebKam Studio output"));
    setAttribute(Qt::WA_OpaquePaintEvent);
    setMouseTracking(true);
    resize(1280, 720);
    setMinimumSize(320, 180);
    m_poll->setInterval(15);
    connect(m_poll, &QTimer::timeout, this, &OutputWindow::poll);
    // the window is a viewer: it keeps the camera on, like an app would
    m_watch->setInterval(1000);
    connect(m_watch, &QTimer::timeout, this, [this] {
        m_client->watch(3.0);
        // after a restart of the service: tell it again that the window is open
        if (m_client->connected() && m_client->settings().value(QStringLiteral("presenter_output")).toString() != QStringLiteral("window")) {
            m_client->set({{QStringLiteral("presenter_output"), QStringLiteral("window")}});
        }
    });
}

void OutputWindow::showEvent(QShowEvent *e)
{
    QWidget::showEvent(e);
    m_client->set({{QStringLiteral("presenter_output"), QStringLiteral("window")}});
    m_client->watch(3.0);
    m_poll->start();
    m_watch->start();
    Q_EMIT visibilityChanged(true);
}

void OutputWindow::closeEvent(QCloseEvent *e)
{
    m_poll->stop();
    m_watch->stop();
    m_client->set({{QStringLiteral("presenter_output"), QStringLiteral("camera")}});
    if (m_map) {
        m_file.unmap(m_map);
        m_map = nullptr;
    }
    m_file.close();
    m_frame = QImage();
    QWidget::closeEvent(e);
    Q_EMIT visibilityChanged(false);
}

void OutputWindow::poll()
{
    // (re)map when the file appears or changes size
    struct stat st {};
    const bool exists = ::stat(QFile::encodeName(shmPath()).constData(), &st) == 0;
    const qint64 size = exists ? qint64(st.st_size) : 0;
    const quint64 inode = exists ? quint64(st.st_ino) : 0;
    if (size != m_mapSize || inode != m_inode || !m_map) {
        if (m_map) {
            m_file.unmap(m_map);
            m_map = nullptr;
        }
        m_file.close();
        m_mapSize = 0;
        m_inode = inode;
        m_file.setFileName(shmPath());
        if (size > 32 && m_file.open(QIODevice::ReadOnly)) {
            m_map = m_file.map(0, size);
            m_mapSize = m_map ? size : 0;
        }
    }
    if (!m_map) {
        if (QDateTime::currentMSecsSinceEpoch() - m_lastFrameMs > 1000) {
            update();
        }
        return;
    }
    if (std::memcmp(m_map, "SCW1", 4) != 0) {
        return;
    }
    quint64 seq;
    quint32 w, h;
    std::memcpy(&seq, m_map + 4, 8);
    std::memcpy(&w, m_map + 12, 4);
    std::memcpy(&h, m_map + 16, 4);
    if (seq == 0 || seq == m_seq || qint64(w) * h * 3 + 32 > m_mapSize) {   // (0: being written)
        if (QDateTime::currentMSecsSinceEpoch() - m_lastFrameMs > 1000) {
            update();   // shows "waiting" when frames stop
        }
        return;
    }
    // copy, so a frame being written next is never shown half - and check that no new frame
    // started meanwhile (the counter then changed): else keep the last whole one
    QImage copy = QImage(m_map + 32, int(w), int(h), int(w) * 3, QImage::Format_BGR888).copy();
    quint64 after;
    std::memcpy(&after, m_map + 4, 8);
    if (after != seq) {
        return;
    }
    m_seq = seq;
    m_frame = copy;
    m_lastFrameMs = QDateTime::currentMSecsSinceEpoch();
    update();
}

QRect OutputWindow::imageRect() const
{
    if (m_frame.isNull()) {
        return rect();
    }
    const QSize s = m_frame.size().scaled(size(), Qt::KeepAspectRatio);
    return QRect(QPoint((width() - s.width()) / 2, (height() - s.height()) / 2), s);
}

void OutputWindow::paintEvent(QPaintEvent *)
{
    QPainter p(this);
    p.fillRect(rect(), Qt::black);
    const bool fresh = QDateTime::currentMSecsSinceEpoch() - m_lastFrameMs < 1000;
    if (m_frame.isNull() || !fresh) {
        p.setPen(QColor(170, 170, 170));
        p.drawText(rect(), Qt::AlignCenter | Qt::TextWordWrap,
                   m_client->connected() ? QStringLiteral("Waiting for WebKam Studio...\nThe camera is starting.")
                                         : QStringLiteral("The WebKam Studio service is not running."));
        return;
    }
    const QRect r = imageRect();
    p.setRenderHint(QPainter::SmoothPixmapTransform, r.size() != m_frame.size());
    p.drawImage(r, m_frame);
    if (m_dragging) {
        // where it will go (outline) and what is being dragged (under the cursor)
        const bool large = m_client->settings().value(QStringLiteral("presenter")).toString() == QStringLiteral("large");
        const double sc = r.height();
        const QSizeF sz = large ? QSizeF(r.width() * 0.3, sc * m_client->settings().value(QStringLiteral("presenter_size")).toDouble())
                                : QSizeF(1, 1) * sc * m_client->settings().value(QStringLiteral("bubble_size")).toDouble();
        const double m = sc * 28.0 / 720;
        const QString pos = dropPosition(m_dragPos);
        const QRectF target(QPointF(r.left() + (pos.endsWith(QStringLiteral("right")) ? r.width() - sz.width() - m
                                                : pos.endsWith(QStringLiteral("center")) ? (r.width() - sz.width()) / 2 : m),
                                    r.top() + (pos.startsWith(QStringLiteral("top")) ? m : r.height() - sz.height() - (large ? 0 : m))),
                            sz);
        p.setRenderHint(QPainter::Antialiasing);
        p.setPen(QPen(QColor(255, 255, 255, 230), 3, Qt::DashLine));
        p.setBrush(QColor(255, 255, 255, 50));
        large ? p.drawRoundedRect(target, 10, 10) : p.drawEllipse(target);
        p.setPen(QPen(QColor(255, 255, 255, 200), 2));
        p.setBrush(QColor(61, 174, 233, 90));
        const QRectF cur(QPointF(m_dragPos) - QPointF(sz.width() / 2, sz.height() / 2), sz);
        large ? p.drawRoundedRect(cur, 10, 10) : p.drawEllipse(cur);
    }
}

bool OutputWindow::canDrag() const
{
    const QString mode = m_client->settings().value(QStringLiteral("presenter")).toString();
    return (mode == QStringLiteral("small") || mode == QStringLiteral("large")) && !m_frame.isNull();
}

QString OutputWindow::dropPosition(const QPoint &pt) const
{
    const QRect r = imageRect();
    const double fx = std::clamp((pt.x() - r.left()) / double(std::max(1, r.width())), 0.0, 1.0);
    const double fy = std::clamp((pt.y() - r.top()) / double(std::max(1, r.height())), 0.0, 1.0);
    if (m_client->settings().value(QStringLiteral("presenter")).toString() == QStringLiteral("large")) {
        return fx < 1.0 / 3 ? QStringLiteral("bottom-left") : fx > 2.0 / 3 ? QStringLiteral("bottom-right") : QStringLiteral("bottom-center");
    }
    return QStringLiteral("%1-%2").arg(fy < 0.5 ? QStringLiteral("top") : QStringLiteral("bottom"),
                                       fx < 0.5 ? QStringLiteral("left") : QStringLiteral("right"));
}

void OutputWindow::mousePressEvent(QMouseEvent *e)
{
    if (e->button() == Qt::LeftButton && canDrag()) {
        m_dragging = true;
        m_dragPos = e->position().toPoint();
        setCursor(Qt::ClosedHandCursor);
        update();
    }
}

void OutputWindow::mouseMoveEvent(QMouseEvent *e)
{
    if (m_dragging) {
        m_dragPos = e->position().toPoint();
        update();
    } else {
        setCursor(canDrag() ? Qt::OpenHandCursor : Qt::ArrowCursor);
    }
}

void OutputWindow::mouseReleaseEvent(QMouseEvent *e)
{
    if (!m_dragging) {
        return;
    }
    m_dragging = false;
    setCursor(Qt::OpenHandCursor);
    m_client->set({{QStringLiteral("presenter_output"), QStringLiteral("window")},
                   {QStringLiteral("presenter_position"), dropPosition(e->position().toPoint())}});
    update();
}
