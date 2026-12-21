// SPDX-FileCopyrightText: 2026 The WebKam Studio authors
// SPDX-License-Identifier: GPL-3.0-or-later
// The output window: WebKam Studio's presenter picture (or the camera picture) in a normal window,
// to be chosen in an app's screen sharing. While it is open the camera sends the normal picture.
#pragma once

#include <QFile>
#include <QImage>
#include <QWidget>

class QTimer;
class WebKamClient;

class OutputWindow : public QWidget
{
    Q_OBJECT
public:
    explicit OutputWindow(WebKamClient *client, QWidget *parent = nullptr);

Q_SIGNALS:
    void visibilityChanged(bool visible);

protected:
    void paintEvent(QPaintEvent *e) override;
    void showEvent(QShowEvent *e) override;
    void closeEvent(QCloseEvent *e) override;
    void mousePressEvent(QMouseEvent *e) override;
    void mouseMoveEvent(QMouseEvent *e) override;
    void mouseReleaseEvent(QMouseEvent *e) override;

private:
    void poll();
    QRect imageRect() const;
    QString dropPosition(const QPoint &p) const;
    bool canDrag() const;

    WebKamClient *m_client;
    QFile m_file;
    uchar *m_map = nullptr;
    qint64 m_mapSize = 0;
    quint64 m_inode = 0;            // the file mapped (a new size comes as a new file)
    quint64 m_seq = 0;
    QImage m_frame;
    QTimer *m_poll;
    QTimer *m_watch;
    qint64 m_lastFrameMs = 0;
    bool m_dragging = false;
    QPoint m_dragPos;
};
