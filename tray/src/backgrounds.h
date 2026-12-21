// SPDX-FileCopyrightText: 2026 The WebKam Studio authors
// SPDX-License-Identifier: GPL-3.0-or-later
// Background choices: history of the backgrounds in use, the list the picker shows, thumbnails.
#pragma once

#include <QIcon>
#include <QPixmap>
#include <QSize>
#include <QStringList>

class QJsonObject;

namespace Backgrounds
{
// A background is what the service's "replace" takes: an image path, "#rrggbb" or "blur".
constexpr int kMaxRecent = 12;

// Most recent first; files that no longer exist are dropped.
QStringList recent();
void remember(const QString &spec);   // called whenever the service reports a background in use
// Takes a background out of the picker: out of the history, and images of the WebKam Studio folder
// are hidden (the file stays). Using it again brings it back.
void forget(const QString &spec);

struct Entry {
    QString spec;
    bool recent = false;
};
// What the picker offers: the recent ones, then the other images of the WebKam Studio folder (from the
// service state), then "blur".
QList<Entry> choices(const QJsonObject &state);

QString label(const QString &spec);
// Thumbnail of the given size (cached): the image, the colour, or a drawn "blurred room" tile.
QPixmap thumbnail(const QString &spec, const QSize &size);
// A video file, or a video / animated image (GIF, WebP).
bool isVideo(const QString &spec);
bool isMoving(const QString &spec);
} // namespace Backgrounds
