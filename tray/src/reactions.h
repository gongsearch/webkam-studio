// SPDX-FileCopyrightText: 2026 The WebKam Studio authors
// SPDX-License-Identifier: GPL-3.0-or-later
// Reactions and effects: names as the service knows them, labels, emoji icons.
#pragma once

#include <QIcon>
#include <QList>
#include <QString>

namespace Reactions
{
struct Reaction {
    QString name;      // as in effects.REACTIONS
    QString label;
    QString emoji;
};
const QList<Reaction> &all();
// The emoji drawn into an icon (Noto Color Emoji), or a theme icon if it cannot be drawn.
QIcon icon(const QString &emoji, int size = 48);
} // namespace Reactions
