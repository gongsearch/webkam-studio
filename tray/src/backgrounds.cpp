// SPDX-FileCopyrightText: 2026 The WebKam Studio authors
// SPDX-License-Identifier: GPL-3.0-or-later
#include "backgrounds.h"

#include <QCryptographicHash>
#include <QDateTime>
#include <QDir>
#include <QFileInfo>
#include <QProcess>
#include <QStandardPaths>
#include <QHash>
#include <QImageReader>
#include <QJsonArray>
#include <QJsonObject>
#include <QLinearGradient>
#include <QPainter>
#include <QPainterPath>

#include <algorithm>
#include <QSettings>

namespace
{
const QString kKey = QStringLiteral("recentBackgrounds");
const QString kHidden = QStringLiteral("hiddenBackgrounds");

bool isFile(const QString &spec)
{
    return spec != QStringLiteral("blur") && !spec.startsWith(QLatin1Char('#'));
}

bool exists(const QString &spec)
{
    return !isFile(spec) || QFileInfo::exists(spec);
}

// the same image may be reported as "name.png" (config) or "/abs/path/name.png" (service)
bool same(const QString &a, const QString &b)
{
    return a == b || (isFile(a) && isFile(b) && QFileInfo(a).fileName() == QFileInfo(b).fileName()
                      && (QFileInfo(a).isRelative() || QFileInfo(b).isRelative()));
}
} // namespace

namespace Backgrounds
{
QStringList recent()
{
    QStringList out;
    for (const QString &s : QSettings().value(kKey).toStringList()) {
        if (exists(s)) {
            out << s;
        }
    }
    return out;
}

void remember(const QString &spec)
{
    if (spec.isEmpty() || spec == QStringLiteral("blur") || !exists(spec)) {
        return;
    }
    QStringList hidden = QSettings().value(kHidden).toStringList();
    if (hidden.removeIf([&](const QString &s) { return same(s, spec); }) > 0) {
        QSettings().setValue(kHidden, hidden);      // in use again: show it again
    }
    QStringList list = recent();
    if (!list.isEmpty() && same(list.first(), spec)) {
        return;
    }
    list.erase(std::remove_if(list.begin(), list.end(), [&](const QString &s) { return same(s, spec); }), list.end());
    list.prepend(spec);
    while (list.size() > kMaxRecent) {
        list.removeLast();
    }
    QSettings().setValue(kKey, list);
}

void forget(const QString &spec)
{
    QStringList list = recent();
    list.erase(std::remove_if(list.begin(), list.end(), [&](const QString &s) { return same(s, spec); }), list.end());
    QSettings().setValue(kKey, list);
    QStringList hidden = QSettings().value(kHidden).toStringList();
    if (!hidden.contains(spec)) {
        hidden << spec;
        QSettings().setValue(kHidden, hidden);
    }
}

QList<Entry> choices(const QJsonObject &state)
{
    QList<Entry> out;
    auto has = [&](const QString &spec) {
        return std::any_of(out.cbegin(), out.cend(), [&](const Entry &e) { return same(e.spec, spec); });
    };
    for (const QString &s : recent()) {
        out.append({s, true});
    }
    const QStringList hidden = QSettings().value(kHidden).toStringList();
    for (const QJsonValue &v : state.value(QStringLiteral("images")).toArray()) {
        const bool isHidden = std::any_of(hidden.cbegin(), hidden.cend(), [&](const QString &h) { return same(h, v.toString()); });
        if (!has(v.toString()) && !isHidden) {
            out.append({v.toString(), false});
        }
    }
    out.append({QStringLiteral("blur"), false});
    return out;
}

QString label(const QString &spec)
{
    if (spec == QStringLiteral("blur")) {
        return QStringLiteral("Blur the real room");
    }
    if (spec.startsWith(QLatin1Char('#'))) {
        return QStringLiteral("Colour %1").arg(spec);
    }
    return QFileInfo(spec).completeBaseName();
}

bool isVideo(const QString &spec)
{
    static const QStringList ext = {QStringLiteral("mp4"), QStringLiteral("m4v"), QStringLiteral("mkv"), QStringLiteral("webm"),
                                    QStringLiteral("mov"), QStringLiteral("avi"), QStringLiteral("ogv")};
    return ext.contains(QFileInfo(spec).suffix().toLower());
}

bool isMoving(const QString &spec)
{
    if (isVideo(spec)) {
        return true;
    }
    QImageReader r(spec);
    return r.supportsAnimation() && r.imageCount() > 1;
}

namespace
{
// A still from a video (ffmpegthumbnailer, a sixth into the video), cached in ~/.cache.
QString videoStill(const QString &path)
{
    const QFileInfo fi(path);
    const QByteArray id = QCryptographicHash::hash((fi.absoluteFilePath() + QString::number(fi.lastModified().toSecsSinceEpoch())).toUtf8(),
                                                   QCryptographicHash::Md5).toHex();
    const QString dir = QStandardPaths::writableLocation(QStandardPaths::CacheLocation) + QStringLiteral("/thumbs");
    const QString out = dir + QLatin1Char('/') + QString::fromLatin1(id) + QStringLiteral(".png");
    if (QFile::exists(out)) {
        return out;
    }
    QDir().mkpath(dir);
    QProcess proc;
    proc.start(QStringLiteral("ffmpegthumbnailer"), {QStringLiteral("-i"), path, QStringLiteral("-o"), out, QStringLiteral("-s"), QStringLiteral("320"),
                                                     QStringLiteral("-t"), QStringLiteral("15%"), QStringLiteral("-c"), QStringLiteral("png")});
    proc.waitForFinished(5000);
    return QFile::exists(out) ? out : QString();
}

void playBadge(QPainter &p, const QSize &size)
{
    const qreal d = std::max<qreal>(12, size.height() * 0.32);
    const QRectF c(4, size.height() - d - 4, d, d);
    p.setClipping(false);
    p.setPen(Qt::NoPen);
    p.setBrush(QColor(0, 0, 0, 150));
    p.drawEllipse(c);
    QPainterPath tri;
    tri.moveTo(c.left() + d * 0.38, c.top() + d * 0.27);
    tri.lineTo(c.left() + d * 0.38, c.bottom() - d * 0.27);
    tri.lineTo(c.left() + d * 0.75, c.center().y());
    tri.closeSubpath();
    p.setBrush(Qt::white);
    p.drawPath(tri);
}
} // namespace

QPixmap thumbnail(const QString &spec, const QSize &size)
{
    static QHash<QString, QPixmap> cache;
    const QString key = spec + QLatin1Char('@') + QString::number(size.width()) + QLatin1Char('x') + QString::number(size.height());
    if (auto it = cache.constFind(key); it != cache.cend()) {
        return *it;
    }
    QPixmap pm(size);
    pm.fill(Qt::transparent);
    QPainter p(&pm);
    p.setRenderHint(QPainter::Antialiasing);
    const QRectF r(0.5, 0.5, size.width() - 1, size.height() - 1);
    if (spec == QStringLiteral("blur")) {
        // a soft "out of focus room": blurred blobs on a grey gradient
        QLinearGradient g(r.topLeft(), r.bottomRight());
        g.setColorAt(0, QColor(96, 104, 112));
        g.setColorAt(1, QColor(52, 58, 66));
        p.setBrush(g);
        p.setPen(Qt::NoPen);
        p.drawRoundedRect(r, 4, 4);
        const QList<QPair<QPointF, QColor>> blobs = {{{0.25, 0.4}, QColor(200, 170, 120, 110)},
                                                     {{0.7, 0.35}, QColor(140, 180, 210, 110)},
                                                     {{0.5, 0.75}, QColor(120, 150, 110, 110)}};
        for (const auto &b : blobs) {
            const QPointF c(r.width() * b.first.x(), r.height() * b.first.y());
            QRadialGradient rg(c, r.height() * 0.45);
            rg.setColorAt(0, b.second);
            rg.setColorAt(1, Qt::transparent);
            p.setBrush(rg);
            p.drawEllipse(c, r.height() * 0.45, r.height() * 0.45);
        }
    } else if (spec.startsWith(QLatin1Char('#'))) {
        p.setBrush(QColor(spec));
        p.setPen(QColor(0, 0, 0, 60));
        p.drawRoundedRect(r, 4, 4);
    } else {
        const bool video = isVideo(spec);
        QImageReader reader(video ? videoStill(spec) : spec);
        reader.setAutoTransform(true);
        const QSize full = reader.size();
        if (full.isValid()) {
            // cover the tile, like the service covers the frame
            reader.setScaledSize(full.scaled(size, Qt::KeepAspectRatioByExpanding));
        }
        const QImage img = reader.read();
        if (img.isNull()) {
            p.setBrush(QColor(80, 80, 80));
            p.setPen(Qt::NoPen);
            p.drawRoundedRect(r, 4, 4);
        } else {
            QPainterPath clip;
            clip.addRoundedRect(r, 4, 4);
            p.setClipPath(clip);
            const QRect src((img.width() - size.width()) / 2, (img.height() - size.height()) / 2, size.width(), size.height());
            p.drawImage(QRect(QPoint(0, 0), size), img, src);
        }
        if (isMoving(spec)) {
            playBadge(p, size);    // video or animated image
        }
    }
    p.end();
    cache.insert(key, pm);
    return pm;
}
} // namespace Backgrounds
