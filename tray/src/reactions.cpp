// SPDX-FileCopyrightText: 2026 The WebKam Studio authors
// SPDX-License-Identifier: GPL-3.0-or-later
#include "reactions.h"

#include <QFont>
#include <QFontMetrics>
#include <QHash>
#include <QImage>
#include <algorithm>
#include <QPainter>
#include <QPixmap>

namespace Reactions
{
const QList<Reaction> &all()
{
    static const QList<Reaction> list = {
        {QStringLiteral("hearts"), QStringLiteral("Hearts"), QStringLiteral("\u2764\uFE0F")},
        {QStringLiteral("thumbs_up"), QStringLiteral("Thumbs up"), QStringLiteral("\U0001F44D")},
        {QStringLiteral("thumbs_down"), QStringLiteral("Thumbs down"), QStringLiteral("\U0001F44E")},
        {QStringLiteral("balloons"), QStringLiteral("Balloons"), QStringLiteral("\U0001F388")},
        {QStringLiteral("confetti"), QStringLiteral("Confetti"), QStringLiteral("\U0001F389")},
        {QStringLiteral("fireworks"), QStringLiteral("Fireworks"), QStringLiteral("\U0001F386")},
        {QStringLiteral("rain"), QStringLiteral("Rain"), QStringLiteral("\U0001F327\uFE0F")},
        {QStringLiteral("lasers"), QStringLiteral("Laser show"), QStringLiteral("\U0001FAA9")},
        {QStringLiteral("laugh"), QStringLiteral("Laughing"), QStringLiteral("\U0001F602")},
        {QStringLiteral("love"), QStringLiteral("Love it"), QStringLiteral("\U0001F60D")},
        {QStringLiteral("wow"), QStringLiteral("Wow"), QStringLiteral("\U0001F62E")},
        {QStringLiteral("sad"), QStringLiteral("Sad"), QStringLiteral("\U0001F622")},
        {QStringLiteral("clap"), QStringLiteral("Applause"), QStringLiteral("\U0001F44F")},
        {QStringLiteral("fire"), QStringLiteral("Fire"), QStringLiteral("\U0001F525")},
        {QStringLiteral("party"), QStringLiteral("Party"), QStringLiteral("\U0001F973")},
        {QStringLiteral("pray"), QStringLiteral("Thanks"), QStringLiteral("\U0001F64F")},
        {QStringLiteral("wave"), QStringLiteral("Wave"), QStringLiteral("\U0001F44B")},
        {QStringLiteral("hundred"), QStringLiteral("100"), QStringLiteral("\U0001F4AF")},
        {QStringLiteral("thinking"), QStringLiteral("Thinking"), QStringLiteral("\U0001F914")},
        {QStringLiteral("rocket"), QStringLiteral("Rocket"), QStringLiteral("\U0001F680")},
    };
    return list;
}

QIcon icon(const QString &emoji, int size)
{
    static QHash<QString, QIcon> cache;
    const QString key = emoji + QString::number(size);
    if (auto it = cache.constFind(key); it != cache.constEnd()) {
        return *it;
    }
    QIcon result;
    for (int s : {size, size * 2}) {
        // draw large, crop to the visible pixels, then centre: fonts place emoji slightly off-centre
        const int big = s * 2;
        QImage canvas(big, big, QImage::Format_ARGB32_Premultiplied);
        canvas.fill(Qt::transparent);
        {
            QPainter p(&canvas);
            p.setRenderHint(QPainter::TextAntialiasing);
            QFont f(QStringLiteral("Noto Color Emoji"));
            f.setPixelSize(int(s * 1.2));
            p.setFont(f);
            p.drawText(QRect(0, 0, big, big), Qt::AlignCenter, emoji);
        }
        int x0 = big, y0 = big, x1 = -1, y1 = -1;
        for (int y = 0; y < big; ++y) {
            const QRgb *line = reinterpret_cast<const QRgb *>(canvas.constScanLine(y));
            for (int x = 0; x < big; ++x) {
                if (qAlpha(line[x]) > 8) {
                    x0 = std::min(x0, x);
                    x1 = std::max(x1, x);
                    y0 = std::min(y0, y);
                    y1 = std::max(y1, y);
                }
            }
        }
        QPixmap pm(s, s);
        pm.fill(Qt::transparent);
        if (x1 >= x0 && y1 >= y0) {
            const QImage glyph = canvas.copy(x0, y0, x1 - x0 + 1, y1 - y0 + 1)
                                     .scaled(int(s * 0.92), int(s * 0.92), Qt::KeepAspectRatio, Qt::SmoothTransformation);
            QPainter p(&pm);
            p.drawImage((s - glyph.width()) / 2, (s - glyph.height()) / 2, glyph);
        }
        result.addPixmap(pm);
    }
    cache.insert(key, result);
    return result;
}
} // namespace Reactions
