// SPDX-FileCopyrightText: 2026 The WebKam Studio authors
// SPDX-License-Identifier: GPL-3.0-or-later
#include "client.h"

#include <QDBusConnection>
#include <QDBusMessage>
#include <QDBusPendingCallWatcher>
#include <QDBusPendingReply>
#include <QJsonArray>
#include <QJsonDocument>
#include <QTimer>

namespace
{
const QString kService = QStringLiteral("io.github.webkam_studio");
const QString kPath = QStringLiteral("/io/github/webkam_studio");
const QString kIface = QStringLiteral("io.github.webkam_studio.Control");
} // namespace

WebKamClient::WebKamClient(QObject *parent)
    : QObject(parent)
    , m_timer(new QTimer(this))
{
    connect(m_timer, &QTimer::timeout, this, &WebKamClient::refresh);
    m_timer->start(5000);
    QTimer::singleShot(0, this, &WebKamClient::refresh);
}

void WebKamClient::setPollInterval(int ms)
{
    if (m_timer->interval() != ms) {
        m_timer->setInterval(ms);
    }
}

QJsonObject WebKamClient::settings() const
{
    return m_state.value(QStringLiteral("settings")).toObject();
}

QJsonObject WebKamClient::status() const
{
    return m_state.value(QStringLiteral("status")).toObject();
}

void WebKamClient::call(const QString &method, const QVariantList &args, std::function<void(const QJsonObject &)> done)
{
    QDBusMessage msg = QDBusMessage::createMethodCall(kService, kPath, kIface, method);
    msg.setArguments(args);
    auto *w = new QDBusPendingCallWatcher(QDBusConnection::sessionBus().asyncCall(msg, 5000), this);
    connect(w, &QDBusPendingCallWatcher::finished, this, [this, w, done, method] {
        w->deleteLater();
        QDBusPendingReply<QString> reply = *w;
        if (reply.isError()) {
            const QString name = reply.error().name();
            const bool gone = name == QStringLiteral("org.freedesktop.DBus.Error.ServiceUnknown")
                || name == QStringLiteral("org.freedesktop.DBus.Error.NoReply")
                || name == QStringLiteral("org.freedesktop.DBus.Error.UnknownObject");
            if (gone) {
                if (m_connected) {
                    m_connected = false;
                    m_state = QJsonObject();
                    Q_EMIT connectionChanged(false);
                    Q_EMIT stateChanged();
                }
            }
            m_error = reply.error().message();
            if (!gone) {    // "not running" is shown by the window itself, no error message for it
                Q_EMIT failed(m_error);
            }
            // always finish the call, or e.g. GetState stays "pending" and is never asked again
            done(QJsonObject{{QStringLiteral("error"), m_error}});
            return;
        }
        if (!m_connected) {
            m_connected = true;
            Q_EMIT connectionChanged(true);
        }
        done(QJsonDocument::fromJson(reply.value().toUtf8()).object());
    });
}

void WebKamClient::refresh()
{
    if (m_statePending) {
        return;
    }
    m_statePending = true;
    call(QStringLiteral("GetState"), {}, [this](const QJsonObject &o) {
        m_statePending = false;
        if (o.contains(QStringLiteral("error"))) {
            return;
        }
        m_state = o;
        Q_EMIT stateChanged();
    });
}

void WebKamClient::set(const QVariantMap &values)
{
    const QString json = QString::fromUtf8(QJsonDocument(QJsonObject::fromVariantMap(values)).toJson(QJsonDocument::Compact));
    call(QStringLiteral("Set"), {json}, [this](const QJsonObject &) {
        // the service applies changes between two frames: read back a moment later
        QTimer::singleShot(300, this, &WebKamClient::refresh);
    });
}

void WebKamClient::reload()
{
    call(QStringLiteral("Reload"), {}, [this](const QJsonObject &) {
        QTimer::singleShot(800, this, &WebKamClient::refresh);
    });
}

void WebKamClient::react(const QString &name)
{
    call(QStringLiteral("React"), {name}, [this](const QJsonObject &r) {
        if (r.contains(QStringLiteral("error"))) {
            Q_EMIT reactionFailed(r.value(QStringLiteral("error")).toString());
        }
    });
}

void WebKamClient::invoke(const QString &method, const QVariantList &args)
{
    call(method, args, [this](const QJsonObject &r) {
        if (r.contains(QStringLiteral("error"))) {
            Q_EMIT actionFailed(r.value(QStringLiteral("error")).toString());
        }
        QTimer::singleShot(300, this, &WebKamClient::refresh);
    });
}

void WebKamClient::record(const QString &action)
{
    call(QStringLiteral("Record"), {action}, [this](const QJsonObject &r) {
        if (r.contains(QStringLiteral("error"))) {
            Q_EMIT actionFailed(r.value(QStringLiteral("error")).toString());
        } else {
            Q_EMIT recorded(r);
        }
        QTimer::singleShot(300, this, &WebKamClient::refresh);
    });
}

void WebKamClient::watch(double seconds)
{
    call(QStringLiteral("Watch"), {seconds}, [](const QJsonObject &) {});
}

void WebKamClient::save(bool dryRun)
{
    call(QStringLiteral("Save"), {dryRun ? QStringLiteral("true") : QStringLiteral("false")}, [this, dryRun](const QJsonObject &o) {
        QStringList changes;
        for (const QJsonValue &v : o.value(QStringLiteral("changes")).toArray()) {
            changes << v.toString();
        }
        Q_EMIT saved(dryRun, o.value(QStringLiteral("file")).toString(), changes, o.value(QStringLiteral("error")).toString());
    });
}

void WebKamClient::requestPreview(int width, const QString &view)
{
    if (m_previewPending || !m_connected) {
        return;
    }
    m_previewPending = true;
    QDBusMessage msg = QDBusMessage::createMethodCall(kService, kPath, kIface, QStringLiteral("GetPreview"));
    msg.setArguments({width, view});
    auto *w = new QDBusPendingCallWatcher(QDBusConnection::sessionBus().asyncCall(msg, 3000), this);
    connect(w, &QDBusPendingCallWatcher::finished, this, [this, w] {
        w->deleteLater();
        m_previewPending = false;
        QDBusPendingReply<QByteArray> reply = *w;
        if (reply.isError()) {
            return;
        }
        if (reply.value() == m_lastPreview && !m_lastPreview.isEmpty()) {
            return;     // no new frame since the last request
        }
        m_lastPreview = reply.value();
        QImage img;
        if (!m_lastPreview.isEmpty()) {
            img.loadFromData(m_lastPreview, "JPG");
        }
        Q_EMIT preview(img);
    });
}
