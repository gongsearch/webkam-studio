// SPDX-FileCopyrightText: 2026 The WebKam Studio authors
// SPDX-License-Identifier: GPL-3.0-or-later
// D-Bus client for the WebKam Studio service (io.github.webkam_studio.Control, see webkam_studio.py ControlServer).
#pragma once

#include <QImage>
#include <functional>
#include <QJsonObject>
#include <QObject>
#include <QStringList>
#include <QVariantMap>

class QTimer;

class WebKamClient : public QObject
{
    Q_OBJECT
public:
    explicit WebKamClient(QObject *parent = nullptr);

    // Poll the state every `ms` (the window asks for 1 s, the tray alone for 5 s).
    void setPollInterval(int ms);
    void refresh();

    bool connected() const { return m_connected; }
    const QJsonObject &state() const { return m_state; }
    QJsonObject settings() const;
    QJsonObject status() const;
    QString lastError() const { return m_error; }

    void set(const QVariantMap &values);
    void reload();
    // Keep the camera on for the next `seconds` (the window's preview counts as a viewer).
    void watch(double seconds);
    // Writes the changed values into webkam-studio.toml; dryRun only reports what would change.
    void save(bool dryRun);
    void requestPreview(int width, const QString &view);
    // Plays a reaction (hearts, confetti, ...); reactionFailed() if it cannot (e.g. camera off).
    void react(const QString &name);
    // Any other method (SaveScene, ApplyScene, DeleteScene, ChooseScreen): refreshes the state
    // afterwards; actionFailed() with the service's message if it refuses.
    void invoke(const QString &method, const QVariantList &args = {});
    // Recording: "start", "stop" or "toggle"; recorded() with the service's answer.
    void record(const QString &action);

Q_SIGNALS:
    void stateChanged();
    void connectionChanged(bool connected);
    void preview(const QImage &image);
    void saved(bool dryRun, const QString &file, const QStringList &changes, const QString &error);
    void failed(const QString &message);
    void reactionFailed(const QString &message);
    void actionFailed(const QString &message);
    void recorded(const QJsonObject &result);

private:
    void call(const QString &method, const QVariantList &args, std::function<void(const QJsonObject &)> done);

    QTimer *m_timer;
    QJsonObject m_state;
    QString m_error;
    bool m_connected = false;
    bool m_statePending = false;
    bool m_previewPending = false;
    QByteArray m_lastPreview;
};
