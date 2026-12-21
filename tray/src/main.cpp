// SPDX-FileCopyrightText: 2026 The WebKam Studio authors
// SPDX-License-Identifier: GPL-3.0-or-later
// WebKam Studio Tray: live tuning of the WebKam Studio virtual camera (talks to the service over D-Bus).
#include "backgrounds.h"
#include "client.h"
#include "outputwindow.h"
#include "reactions.h"
#include "tunerwindow.h"

#include <KGlobalAccel>
#include <KStatusNotifierItem>

#include <QAction>
#include <QActionGroup>
#include <QApplication>
#include <QCommandLineParser>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QHash>
#include <QJsonObject>
#include <QJsonArray>
#include <QMenu>
#include <QProcess>
#include <QSettings>
#include <QStandardPaths>
#include <QTimer>

namespace
{
const QString kDesktopFile = QStringLiteral("io.github.webkam_studio.Tray.desktop");

QIcon icon(const QString &name)
{
    return QIcon::hasThemeIcon(name) ? QIcon::fromTheme(name) : QIcon(QStringLiteral(":/icons/") + name + QStringLiteral(".svg"));
}

QString autostartPath()
{
    return QStandardPaths::writableLocation(QStandardPaths::ConfigLocation) + QStringLiteral("/autostart/") + kDesktopFile;
}

bool setAutostart(bool on)
{
    const QString path = autostartPath();
    if (!on) {
        return !QFile::exists(path) || QFile::remove(path);
    }
    QDir().mkpath(QFileInfo(path).absolutePath());
    QFile f(path);
    if (!f.open(QIODevice::WriteOnly | QIODevice::Truncate)) {
        return false;
    }
    f.write(QStringLiteral("[Desktop Entry]\nType=Application\nName=WebKam Studio Tray\n"
                           "Comment=Live-tune the WebKam Studio virtual camera\n"
                           "Exec=\"%1\"\nIcon=webkam-studio-tray\nX-KDE-autostart-phase=2\n")
                .arg(QCoreApplication::applicationFilePath())   // (quoted: a path may have spaces)
                .toUtf8());
    return true;
}

// Makes an action available as a global shortcut (System Settings > Keyboard > Shortcuts >
// WebKam Studio). No default keys, so nothing clashes; the user picks them.
void globalShortcut(QAction *a, const QString &id)
{
    a->setObjectName(id);
    a->setProperty("componentName", QStringLiteral("webkam-studio-tray"));
    a->setProperty("componentDisplayName", QStringLiteral("WebKam Studio"));
    KGlobalAccel::self()->setDefaultShortcut(a, {});
    KGlobalAccel::self()->setShortcut(a, {}, KGlobalAccel::Autoloading);
}

void showWindow(TunerWindow &w)
{
    w.show();
    w.raise();
    w.activateWindow();
}
} // namespace

int main(int argc, char **argv)
{
    QApplication app(argc, argv);
    QApplication::setApplicationName(QStringLiteral("webkam-studio-tray"));
    QApplication::setOrganizationName(QStringLiteral("webkam-studio-tray"));
    QApplication::setApplicationDisplayName(QStringLiteral("WebKam Studio"));
    QApplication::setApplicationVersion(QStringLiteral(SCTRAY_VERSION));
    QApplication::setDesktopFileName(QStringLiteral("io.github.webkam_studio.Tray"));
    QApplication::setQuitOnLastWindowClosed(false);

    QCommandLineParser parser;
    parser.setApplicationDescription(QStringLiteral("Live tuning of the WebKam Studio virtual camera."));
    parser.addHelpOption();
    parser.addVersionOption();
    QCommandLineOption shotOpt(QStringLiteral("screenshot"), QStringLiteral("Render the window to a PNG file, then exit."),
                               QStringLiteral("file"));
    QCommandLineOption showOpt(QStringLiteral("show"), QStringLiteral("Open the window right away."));
    parser.addOption(shotOpt);
    parser.addOption(showOpt);
    parser.process(app);

    WebKamClient client;
    TunerWindow window(&client);
    window.setWindowIcon(icon(QStringLiteral("webkam-studio-tray")));

    if (parser.isSet(shotOpt)) {
        const QString file = parser.value(shotOpt);
        window.setHoldCamera(false);   // a screenshot must not switch the camera and light on
        window.show();
        QTimer::singleShot(2500, &app, [&] { app.exit(window.grab().save(file, "PNG") ? 0 : 1); });
        return app.exec();
    }

    KStatusNotifierItem sni(QStringLiteral("webkam-studio-tray"));
    sni.setCategory(KStatusNotifierItem::Hardware);
    sni.setTitle(QStringLiteral("WebKam Studio"));
    QObject::connect(&sni, &KStatusNotifierItem::activateRequested, &window, [&window](bool, const QPoint &) {
        if (window.isVisible() && window.isActiveWindow()) {
            window.hide();
        } else {
            showWindow(window);
        }
    });

    auto *menu = sni.contextMenu();
    auto *tune = menu->addAction(QIcon::fromTheme(QStringLiteral("configure")), QStringLiteral("Tune..."));
    QObject::connect(tune, &QAction::triggered, &window, [&window] { showWindow(window); });

    // Scenes: one action per scene (also a global shortcut), kept in step with the service's list.
    auto *sceneMenu = menu->addMenu(QIcon::fromTheme(QStringLiteral("bookmarks")), QStringLiteral("Scenes"));
    auto *sceneGroup = new QActionGroup(sceneMenu);
    auto *sceneActions = new QHash<QString, QAction *>;
    auto *noScenes = sceneMenu->addAction(QStringLiteral("No scenes yet (Tune... > Scenes)"));
    noScenes->setEnabled(false);
    auto syncScenes = [&client, sceneMenu, sceneGroup, sceneActions, noScenes] {
        const QJsonObject scenes = client.state().value(QStringLiteral("scenes")).toObject();
        if (!client.connected()) {
            return;
        }
        for (auto it = sceneActions->begin(); it != sceneActions->end();) {
            if (!scenes.contains(it.key())) {
                KGlobalAccel::self()->removeAllShortcuts(it.value());
                delete it.value();
                it = sceneActions->erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = scenes.begin(); it != scenes.end(); ++it) {
            if (!sceneActions->contains(it.key())) {
                const QString name = it.key();
                QAction *a = new QAction(QStringLiteral("Scene: ") + name, sceneMenu);   // the name in System Settings
                a->setCheckable(true);
                a->setActionGroup(sceneGroup);
                globalShortcut(a, QStringLiteral("scene-") + name);
                QObject::connect(a, &QAction::triggered, &client, [&client, name] { client.invoke(QStringLiteral("ApplyScene"), {name}); });
                sceneActions->insert(name, a);
            }
        }
        for (QAction *a : sceneMenu->actions()) {
            sceneMenu->removeAction(a);
        }
        QStringList names = sceneActions->keys();
        names.sort(Qt::CaseInsensitive);
        const QString active = client.state().value(QStringLiteral("scene")).toString();
        for (const QString &n : names) {
            QAction *a = sceneActions->value(n);
            a->setIconText(n);
            a->setText(n);
            a->setChecked(n == active);
            sceneMenu->addAction(a);
        }
        if (names.isEmpty()) {
            sceneMenu->addAction(noScenes);
        }
    };

    // Presenting: be right back, lower third, presenter overlay (each also a global shortcut)
    auto *brbAction = menu->addAction(QIcon::fromTheme(QStringLiteral("im-away")), QStringLiteral("Be right back"));
    brbAction->setCheckable(true);
    globalShortcut(brbAction, QStringLiteral("brb"));
    QObject::connect(brbAction, &QAction::triggered, &client, [&client](bool on) { client.set({{QStringLiteral("brb"), on}}); });
    auto *ltAction = menu->addAction(QIcon::fromTheme(QStringLiteral("view-visible")), QStringLiteral("Show my name (lower third)"));
    globalShortcut(ltAction, QStringLiteral("lower-third"));
    QObject::connect(ltAction, &QAction::triggered, &client, [&client] { client.react(QStringLiteral("lower_third")); });
    auto *ltKeep = menu->addAction(QStringLiteral("Keep my name shown"));
    ltKeep->setCheckable(true);
    globalShortcut(ltKeep, QStringLiteral("lower-third-keep"));
    QObject::connect(ltKeep, &QAction::triggered, &client, [&client](bool on) { client.set({{QStringLiteral("lower_third_always"), on}}); });
    auto *recAction = menu->addAction(QIcon::fromTheme(QStringLiteral("media-record")), QStringLiteral("Record a clip"));
    recAction->setCheckable(true);
    recAction->setToolTip(QStringLiteral("Records what others would see, with your microphone, into your Videos folder."));
    globalShortcut(recAction, QStringLiteral("record"));
    QObject::connect(recAction, &QAction::triggered, &client, [&client](bool on) {
        client.record(on ? QStringLiteral("start") : QStringLiteral("stop"));
    });
    QObject::connect(&client, &WebKamClient::recorded, &sni, [&sni](const QJsonObject &r) {
        const QJsonObject done = r.value(QStringLiteral("finished")).toObject();
        if (!done.isEmpty()) {
            const int sec = int(done.value(QStringLiteral("seconds")).toDouble());
            sni.showMessage(QStringLiteral("Recording saved"),
                            QStringLiteral("%1 (%2:%3)").arg(done.value(QStringLiteral("file")).toString())
                                .arg(sec / 60).arg(sec % 60, 2, 10, QLatin1Char('0')),
                            QStringLiteral("media-record"), 6000);
        }
    });
    auto *presMenu = menu->addMenu(QIcon::fromTheme(QStringLiteral("video-display")), QStringLiteral("Presenter overlay"));
    auto *outWin = new OutputWindow(&client);
    outWin->setWindowIcon(icon(QStringLiteral("webkam-studio-tray")));
    auto *outAction = new QAction(QIcon::fromTheme(QStringLiteral("window-new")), QStringLiteral("Output window for screen sharing"), presMenu);
    outAction->setCheckable(true);
    outAction->setToolTip(QStringLiteral("Opens a window with the presenter picture: share it as a window in your call app. "
                                         "Meanwhile the camera sends the normal picture."));
    globalShortcut(outAction, QStringLiteral("output-window"));
    QObject::connect(outAction, &QAction::triggered, outWin, [outWin](bool on) {
        if (on) {
            outWin->show();
            outWin->raise();
        } else {
            outWin->close();
        }
    });
    QObject::connect(outWin, &OutputWindow::visibilityChanged, outAction, &QAction::setChecked);
    // after a (re)start of the service or the tray: the camera sends the overlay unless the window is open
    QObject::connect(&client, &WebKamClient::connectionChanged, outWin, [&client, outWin](bool up) {
        if (up) {
            client.set({{QStringLiteral("presenter_output"), outWin->isVisible() ? QStringLiteral("window") : QStringLiteral("camera")}});
        }
    });
    QObject::connect(&window, &TunerWindow::openOutputWindow, outWin, [outWin] {
        outWin->show();
        outWin->raise();
        outWin->activateWindow();
    });
    auto *presGroup = new QActionGroup(presMenu);
    QHash<QString, QAction *> presActions;
    for (const auto &[mode, label] : {std::pair{"off", "Off"}, {"large", "Large: me in front of my screen"}, {"small", "Small: me in a bubble"}}) {
        QAction *a = presMenu->addAction(QStringLiteral("Presenter overlay: ") + QLatin1String(label));
        a->setCheckable(true);
        a->setActionGroup(presGroup);
        globalShortcut(a, QStringLiteral("presenter-") + QLatin1String(mode));
        const QString m = QLatin1String(mode);
        QObject::connect(a, &QAction::triggered, &client, [&client, m] { client.set({{QStringLiteral("presenter"), m}}); });
        a->setText(QLatin1String(label));
        presActions.insert(m, a);
    }
    presMenu->addSeparator();
    presMenu->addAction(outAction);
    QObject::connect(presMenu->addAction(QStringLiteral("Share another screen or window...")), &QAction::triggered, &client,
                     [&client] { client.invoke(QStringLiteral("ChooseScreen")); });
    // a refused change made from the menu (the settings window shows its own): tell in a bubble
    QObject::connect(&client, &WebKamClient::failed, &sni, [&sni, &window](const QString &msg) {
        if (!window.isVisible()) {
            sni.showMessage(QStringLiteral("WebKam Studio"), msg, QStringLiteral("camera-web"), 4000);
        }
    });
    QObject::connect(&client, &WebKamClient::actionFailed, &sni, [&sni](const QString &msg) {
        sni.showMessage(QStringLiteral("WebKam Studio"), msg, QStringLiteral("camera-web"), 4000);
    });
    menu->addSeparator();

    // Reactions and effects: fixed actions, so they can also be global shortcuts.
    auto *fxMenu = menu->addMenu(Reactions::icon(QStringLiteral("\U0001F389"), 22), QStringLiteral("Reactions && effects"));
    for (const Reactions::Reaction &r : Reactions::all()) {
        if (r.name == QStringLiteral("laugh")) {
            fxMenu->addSeparator();     // animations above, emoji reactions below
        }
        QAction *a = fxMenu->addAction(Reactions::icon(r.emoji, 22), r.label);
        globalShortcut(a, QStringLiteral("react-") + r.name);
        const QString name = r.name;
        QObject::connect(a, &QAction::triggered, &client, [&client, name] { client.react(name); });
    }
    fxMenu->addSeparator();
    auto *studio = fxMenu->addAction(QStringLiteral("Studio light"));
    auto *centerStage = fxMenu->addAction(QStringLiteral("Center Stage"));
    auto *portrait = fxMenu->addAction(QStringLiteral("Portrait look (blurred room)"));
    auto *gestures = fxMenu->addAction(QStringLiteral("Hand gestures"));
    for (auto [a, id] : {std::pair{studio, "studio-light"}, {centerStage, "center-stage"}, {portrait, "portrait"}, {gestures, "gestures"}}) {
        a->setCheckable(true);
        globalShortcut(a, QLatin1String(id));
    }
    QObject::connect(studio, &QAction::triggered, &client, [&client](bool on) {
        // on: the last strength used (from the window's slider), default 0.6
        const double level = QSettings().value(QStringLiteral("studioLightLevel"), 0.6).toDouble();
        client.set({{QStringLiteral("studio_light"), on ? level : 0.0}});
    });
    QObject::connect(centerStage, &QAction::triggered, &client, [&client](bool on) { client.set({{QStringLiteral("center_stage"), on}}); });
    QObject::connect(portrait, &QAction::triggered, &client, [&client](bool on) {
        // the portrait look is a kind of room blur: switch to it
        client.set({{QStringLiteral("portrait"), on}});
        if (on) {
            client.set({{QStringLiteral("replace"), QStringLiteral("blur")}});
        }
    });
    QObject::connect(gestures, &QAction::triggered, &client, [&client](bool on) { client.set({{QStringLiteral("gestures"), on}}); });
    fxMenu->addSeparator();
    QObject::connect(fxMenu->addAction(QIcon::fromTheme(QStringLiteral("preferences-desktop-keyboard-shortcut")), QStringLiteral("Keyboard shortcuts...")),
                     &QAction::triggered, &client, [] { QProcess::startDetached(QStringLiteral("systemsettings"), {QStringLiteral("kcm_keys")}); });
    QObject::connect(&client, &WebKamClient::reactionFailed, &sni, [&sni](const QString &msg) {
        sni.showMessage(QStringLiteral("WebKam Studio"), msg, QStringLiteral("camera-web"), 4000);
    });

    // Background, model and output view are rebuilt from the service state each time they open.
    auto *bgMenu = menu->addMenu(QIcon::fromTheme(QStringLiteral("viewimage")), QStringLiteral("Background"));
    QObject::connect(bgMenu, &QMenu::aboutToShow, bgMenu, [bgMenu, &client, &window] {
        bgMenu->clear();
        const QString cur = client.status().value(QStringLiteral("image")).toString();
        auto *group = new QActionGroup(bgMenu);
        bool wasRecent = true;
        for (const Backgrounds::Entry &e : Backgrounds::choices(client.state())) {
            if (wasRecent && !e.recent && !bgMenu->actions().isEmpty()) {
                bgMenu->addSeparator();     // recent ones above, the rest of the folder below
            }
            wasRecent = e.recent;
            QAction *a = bgMenu->addAction(QIcon(Backgrounds::thumbnail(e.spec, QSize(64, 36))), Backgrounds::label(e.spec));
            a->setCheckable(true);
            a->setChecked(e.spec == cur || QFileInfo(e.spec).fileName() == cur);
            a->setActionGroup(group);
            const QString spec = e.spec;
            QObject::connect(a, &QAction::triggered, &client, [&client, spec] { client.set({{QStringLiteral("replace"), spec}}); });
        }
        bgMenu->addSeparator();
        QObject::connect(bgMenu->addAction(QStringLiteral("Other image...")), &QAction::triggered, &window, [&window] {
            window.chooseImageFile();
        });
        QObject::connect(bgMenu->addAction(QStringLiteral("Solid colour...")), &QAction::triggered, &window, [&window] {
            window.chooseColour();
        });
        bgMenu->setEnabled(client.connected());
    });

    auto *modelMenu = menu->addMenu(QIcon::fromTheme(QStringLiteral("im-user")), QStringLiteral("AI model"));
    QObject::connect(modelMenu, &QMenu::aboutToShow, modelMenu, [modelMenu, &client] {
        modelMenu->clear();
        const QString cur = client.settings().value(QStringLiteral("model")).toString();
        const QJsonObject models = client.state().value(QStringLiteral("models")).toObject();
        auto *group = new QActionGroup(modelMenu);
        for (auto it = models.begin(); it != models.end(); ++it) {
            if (!it.value().toBool()) {
                continue;
            }
            const QString m = it.key();
            QAction *a = modelMenu->addAction(TunerWindow::modelLabel(m));
            a->setCheckable(true);
            a->setChecked(m == cur);
            a->setActionGroup(group);
            QObject::connect(a, &QAction::triggered, &client, [&client, m] { client.set({{QStringLiteral("model"), m}}); });
        }
    });

    auto *veto = menu->addAction(QStringLiteral("Chair filter"));
    veto->setCheckable(true);
    veto->setToolTip(QStringLiteral("A second AI model removes what the first wrongly keeps (about 0.6 CPU cores)"));
    QObject::connect(veto, &QAction::triggered, &client, [&client](bool on) {
        client.set({{QStringLiteral("veto"), on ? QStringLiteral("multiclass") : QStringLiteral("off")}});
    });

    auto *viewMenu = menu->addMenu(QIcon::fromTheme(QStringLiteral("view-preview")), QStringLiteral("Output view (what apps get)"));
    QObject::connect(viewMenu, &QMenu::aboutToShow, viewMenu, [viewMenu, &client] {
        viewMenu->clear();
        const QString cur = client.settings().value(QStringLiteral("view")).toString();
        auto *group = new QActionGroup(viewMenu);
        for (const char *v : {"composite", "mask", "diff", "plate", "split"}) {
            const QString view = QLatin1String(v);
            QAction *a = viewMenu->addAction(TunerWindow::viewLabel(view));
            a->setCheckable(true);
            a->setChecked(view == cur);
            a->setActionGroup(group);
            QObject::connect(a, &QAction::triggered, &client, [&client, view] { client.set({{QStringLiteral("view"), view}}); });
        }
    });

    menu->addSeparator();
    auto *restart = menu->addAction(QIcon::fromTheme(QStringLiteral("view-refresh")), QStringLiteral("Restart the service"));
    restart->setToolTip(QStringLiteral("Apps using the camera see a short black picture"));
    QObject::connect(restart, &QAction::triggered, &client, [&client] {
        QProcess::startDetached(QStringLiteral("systemctl"), {QStringLiteral("--user"), QStringLiteral("restart"), QStringLiteral("webkam-studio.service")});
        QTimer::singleShot(3000, &client, &WebKamClient::refresh);
    });
    auto *autostart = menu->addAction(QStringLiteral("Start at login"));
    autostart->setCheckable(true);
    autostart->setChecked(QFile::exists(autostartPath()));
    QObject::connect(autostart, &QAction::triggered, autostart, [autostart](bool on) {
        if (!setAutostart(on)) {
            autostart->setChecked(!on);
        }
    });

    auto updateTray = [&] {
        const bool up = client.connected();
        const QJsonObject st = client.status();
        const bool camera = up && st.value(QStringLiteral("camera_on")).toBool();
        // Plasma hides passive items behind the arrow: stay visible while the service runs (the grey
        // icon already says "camera off"); only hide while there is no service to tune
        sni.setStatus(up ? KStatusNotifierItem::Active : KStatusNotifierItem::Passive);
        const QString name = camera ? QStringLiteral("webkam-studio-tray") : QStringLiteral("webkam-studio-tray-idle");
        if (QIcon::hasThemeIcon(name)) {
            sni.setIconByName(name);
        } else {
            sni.setIconByPixmap(icon(name));
        }
        QString tip;
        if (!up) {
            tip = QStringLiteral("Service not running");
        } else if (!camera) {
            tip = QStringLiteral("Camera off: no app is using WebKam Studio");
        } else {
            tip = QStringLiteral("Camera on · %1 fps").arg(st.value(QStringLiteral("fps")).toDouble(), 0, 'f', 0);
        }
        if (up) {
            tip += QStringLiteral("<br>%1 · %2").arg(TunerWindow::imageLabel(st.value(QStringLiteral("image")).toString()),
                                                    TunerWindow::modelLabel(st.value(QStringLiteral("model_in_use")).toString()));
            if (st.value(QStringLiteral("veto_active")).toBool()) {
                tip += QStringLiteral(" + chair filter");
            }
        }
        sni.setToolTip(icon(QStringLiteral("webkam-studio-tray")), QStringLiteral("WebKam Studio"), tip);
        veto->setEnabled(up);
        veto->setChecked(client.settings().value(QStringLiteral("veto")).toString() != QStringLiteral("off") && up);
        modelMenu->setEnabled(up);
        viewMenu->setEnabled(up);
        const QJsonObject set = client.settings();
        const double level = set.value(QStringLiteral("studio_light")).toDouble();
        if (level > 0) {
            QSettings().setValue(QStringLiteral("studioLightLevel"), level);
        }
        studio->setChecked(level > 0);
        centerStage->setChecked(set.value(QStringLiteral("center_stage")).toBool());
        portrait->setChecked(set.value(QStringLiteral("portrait")).toBool());
        gestures->setChecked(set.value(QStringLiteral("gestures")).toBool());
        fxMenu->setEnabled(up);
        syncScenes();
        sceneMenu->setEnabled(up);
        brbAction->setEnabled(up);
        brbAction->setChecked(set.value(QStringLiteral("brb")).toBool());
        ltAction->setEnabled(up);
        ltKeep->setEnabled(up);
        ltKeep->setChecked(set.value(QStringLiteral("lower_third_always")).toBool());
        recAction->setEnabled(up);
        recAction->setChecked(client.status().value(QStringLiteral("recording")).isObject());
        presMenu->setEnabled(up);
        if (QAction *pa = presActions.value(set.value(QStringLiteral("presenter")).toString())) {
            pa->setChecked(true);
        }
    };
    QObject::connect(&client, &WebKamClient::stateChanged, &sni, updateTray);
    updateTray();

    if (parser.isSet(showOpt)) {
        showWindow(window);
    }
    return app.exec();
}
