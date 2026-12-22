// SPDX-FileCopyrightText: 2026 The WebKam Studio authors
// SPDX-License-Identifier: GPL-3.0-or-later
#include "tunerwindow.h"

#include "backgrounds.h"
#include "reactions.h"
#include "client.h"

#include <QAbstractItemView>
#include <QCheckBox>
#include <QColorDialog>
#include <QComboBox>
#include <QDialog>
#include <QDialogButtonBox>
#include <QTimeEdit>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFileInfo>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QJsonArray>
#include <QInputDialog>
#include <QJsonDocument>
#include <QLabel>
#include <QMouseEvent>
#include <QPainter>
#include <QLineEdit>
#include <QListWidget>
#include <QScrollArea>
#include <QTabWidget>
#include <QToolButton>
#include <QMenu>
#include <QMessageBox>
#include <QProcess>
#include <QPushButton>
#include <QSettings>
#include <QSlider>
#include <QTimer>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>

namespace
{
constexpr int kPreviewW = 640;
constexpr int kPreviewH = 360;
constexpr qint64 kTouchHoldMs = 2500;   // don't overwrite a value the user just moved
const QSize kThumb(184, 104);
const QSize kTile(194, 134);     // thumbnail + label
constexpr int kColumns = 3;

int toSlider(const SliderRow &r, double v)
{
    return int(std::lround((v - r.min) / r.step));
}
double fromSlider(const SliderRow &r, int s)
{
    return r.min + s * r.step;
}

const QString kFile = QStringLiteral("__file");
const QString kColour = QStringLiteral("__colour");
} // namespace

QString TunerWindow::modelLabel(const QString &m)
{
    static const QHash<QString, QString> names = {
        {QStringLiteral("landscape"), QStringLiteral("MediaPipe selfie (fast)")},
        {QStringLiteral("square"), QStringLiteral("MediaPipe selfie, square")},
        {QStringLiteral("pphumanseg"), QStringLiteral("PP-HumanSeg v2 (keeps the chair out)")},
        {QStringLiteral("pphumanseg-tuned"), QStringLiteral("PP-HumanSeg v2, tuned to this room")},
        {QStringLiteral("pphumanseg-v1"), QStringLiteral("PP-HumanSeg v1 (OpenCV zoo)")},
        {QStringLiteral("rvm"), QStringLiteral("Robust Video Matting (best edges; on the GPU if possible)")},
    };
    return names.value(m, m);
}

QString TunerWindow::viewLabel(const QString &v)
{
    static const QHash<QString, QString> names = {
        {QStringLiteral("composite"), QStringLiteral("Result")},
        {QStringLiteral("mask"), QStringLiteral("Mask (white = you)")},
        {QStringLiteral("diff"), QStringLiteral("Evidence (red plate, green AI)")},
        {QStringLiteral("plate"), QStringLiteral("Background plate")},
        {QStringLiteral("split"), QStringLiteral("All four")},
    };
    return names.value(v, v);
}

QString TunerWindow::imageLabel(const QString &spec)
{
    return Backgrounds::label(spec);
}

TunerWindow::TunerWindow(WebKamClient *client, QWidget *parent)
    : QWidget(parent)
    , m_client(client)
    , m_sendTimer(new QTimer(this))
    , m_previewTimer(new QTimer(this))
{
    setWindowTitle(QStringLiteral("WebKam Studio"));
    // preview and status on the left, the tabs on the right (a wide, low window)
    auto *outer = new QHBoxLayout(this);
    outer->setSizeConstraint(QLayout::SetFixedSize);    // grows and shrinks with its content
    auto *left = new QWidget;
    left->setFixedWidth(kPreviewW);
    auto *layout = new QVBoxLayout(left);
    layout->setContentsMargins(0, 0, 0, 0);
    outer->addWidget(left, 0, Qt::AlignTop);

    // ---- preview + status
    m_preview = new QLabel;
    m_preview->setFixedSize(kPreviewW, kPreviewH);
    m_preview->setAlignment(Qt::AlignCenter);
    m_preview->setStyleSheet(QStringLiteral("background: black; color: #aaa;"));
    m_preview->setWordWrap(true);
    m_preview->setMouseTracking(true);
    m_preview->installEventFilter(this);
    layout->addWidget(m_preview);
    auto *viewRow = new QHBoxLayout;
    viewRow->addWidget(new QLabel(QStringLiteral("Preview:")));
    m_previewView = new QComboBox;
    for (const char *v : {"composite", "mask", "diff", "plate", "split"}) {
        m_previewView->addItem(viewLabel(QLatin1String(v)), QLatin1String(v));
    }
    m_previewView->setToolTip(QStringLiteral("What the preview shows. Only here: apps keep getting the result "
                                             "(the tray menu's Output view changes what they get)."));
    m_previewView->setCurrentIndex(std::max(0, m_previewView->findData(QSettings().value(QStringLiteral("previewView"), QStringLiteral("composite")))));
    connect(m_previewView, &QComboBox::currentIndexChanged, this, [this] {
        QSettings().setValue(QStringLiteral("previewView"), m_previewView->currentData());
        requestPreview();
    });
    viewRow->addWidget(m_previewView, 1);
    layout->addLayout(viewRow);
    m_holdCamera = new QCheckBox(QStringLiteral("Turn the camera on for the preview"));
    m_holdCamera->setToolTip(QStringLiteral("While this window is open, WebKam Studio runs as if an app were using it "
                                            "(camera and light on), so you can tune without starting a call."));
    m_holdCamera->setChecked(QSettings().value(QStringLiteral("holdCamera"), true).toBool());
    connect(m_holdCamera, &QCheckBox::toggled, this, [this](bool on) {
        QSettings().setValue(QStringLiteral("holdCamera"), on);
        watch();
    });
    layout->addWidget(m_holdCamera);
    m_status = new QLabel;
    m_status->setWordWrap(true);
    m_status->setTextInteractionFlags(Qt::TextSelectableByMouse);
    layout->addWidget(m_status);

    // ---- service not running
    m_offline = new QLabel(QStringLiteral("The WebKam Studio service is not running, or it is an older version without live control."));
    m_offline->setWordWrap(true);
    m_startService = new QPushButton(QIcon::fromTheme(QStringLiteral("media-playback-start")), QStringLiteral("Start / restart the service"));
    m_startService->setToolTip(QStringLiteral("systemctl --user restart webkam-studio.service (apps using the camera see a short black picture)"));
    connect(m_startService, &QPushButton::clicked, this, [this] {
        QProcess::startDetached(QStringLiteral("systemctl"), {QStringLiteral("--user"), QStringLiteral("restart"), QStringLiteral("webkam-studio.service")});
        QTimer::singleShot(3000, m_client, &WebKamClient::refresh);
    });
    layout->addWidget(m_offline);
    layout->addWidget(m_startService);

    layout->addStretch();
    m_body = new QWidget;
    auto *body = new QVBoxLayout(m_body);
    body->setContentsMargins(0, 0, 0, 0);
    outer->addWidget(m_body, 1);

    // Background, effects and detection share one place below the preview (tabs keep the window small)
    auto *tabs = new QTabWidget;
    body->addWidget(tabs);

    // ---- background
    auto *bgBox = new QWidget;
    auto *bgGrid = new QGridLayout(bgBox);
    // picker: recent backgrounds first, then the WebKam Studio folder, "blur", and the two "choose" tiles
    m_galleryBox = new QWidget;
    m_galleryGrid = new QGridLayout(m_galleryBox);
    m_galleryGrid->setContentsMargins(2, 2, 2, 2);
    m_galleryGrid->setSpacing(4);
    m_galleryScroll = new QScrollArea;
    m_galleryScroll->setWidget(m_galleryBox);
    m_galleryScroll->setWidgetResizable(true);
    m_galleryScroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    // at least two rows; grows with the window, then scrolls
    m_galleryScroll->setMinimumHeight(2 * kTile.height() + 3 * 4 + 2 * m_galleryScroll->frameWidth() + 4);
    m_galleryScroll->setMinimumWidth(kColumns * (kTile.width() + 4) + 30);
    bgGrid->addWidget(m_galleryScroll, 0, 0, 1, 3);
    QList<SliderRow> bgRows = {
        {QStringLiteral("image_blur"), QStringLiteral("Image blur"), 0, 20, 0.5, 1,
         QStringLiteral("Softens the background image (fake depth of field). 0 = sharp.")},
        {QStringLiteral("blur"), QStringLiteral("Room blur"), 2, 80, 1, 0,
         QStringLiteral("How strongly the real room is blurred when 'Blur the real room' is chosen.")},
        {QStringLiteral("light_wrap"), QStringLiteral("Blend me in"), 0, 1, 0.05, 2,
         QStringLiteral("Light wrap and colour match: the background's light spills a little over your edges and your "
                        "colours lean towards the scene's, so you look photographed in it. 0 = off.")},
    };
    auto *bgSliders = new QWidget;
    buildSliders(bgSliders, bgRows, false);
    bgGrid->addWidget(bgSliders, 1, 0, 1, 3);
    m_bgPaused = new QCheckBox(QStringLiteral("Pause the video / animation (it then stands still like an image)"));
    m_bgPaused->setToolTip(QStringLiteral("Moving backgrounds pause by themselves while no app uses the camera."));
    connect(m_bgPaused, &QCheckBox::clicked, this, [this](bool on) { send(QStringLiteral("background_paused"), on); });
    bgGrid->addWidget(m_bgPaused, 2, 0, 1, 3);
    {
        auto *row = new QHBoxLayout;
        auto *timeBtn = new QPushButton(QIcon::fromTheme(QStringLiteral("chronometer")), QStringLiteral("Time of day..."));
        timeBtn->setToolTip(QStringLiteral("Switch the background by itself at set times (e.g. morning, day, evening). "
                                           "A background you pick by hand stays until the next of these times."));
        connect(timeBtn, &QPushButton::clicked, this, &TunerWindow::editTimeBackgrounds);
        m_timeLabel = new QLabel;
        m_timeLabel->setStyleSheet(QStringLiteral("color: palette(placeholder-text);"));
        m_timeLabel->setWordWrap(true);
        row->addWidget(timeBtn);
        row->addWidget(m_timeLabel, 1);
        bgGrid->addLayout(row, 3, 0, 1, 3);
    }
    bgGrid->setColumnStretch(1, 1);
    bgGrid->setRowStretch(0, 1);      // the picker takes the free height
    tabs->addTab(bgBox, QIcon::fromTheme(QStringLiteral("viewimage")), QStringLiteral("Background"));

    // ---- effects
    auto *fxBox = new QWidget;
    auto *fxLayout = new QVBoxLayout(fxBox);
    auto *reactRow = new QGridLayout;
    reactRow->setSpacing(2);
    int reactIndex = 0;
    for (const Reactions::Reaction &r : Reactions::all()) {
        auto *b = new QToolButton;
        b->setIcon(Reactions::icon(r.emoji, 34));
        b->setIconSize(QSize(34, 34));
        b->setFixedSize(88, 62);              // all the same size: icons and labels line up
        b->setText(r.label);
        b->setToolButtonStyle(Qt::ToolButtonTextUnderIcon);
        b->setAutoRaise(true);
        b->setToolTip(QStringLiteral("Plays %1 for a few seconds.").arg(r.label.toLower()));
        b->setObjectName(r.name);
        const QString name = r.name;
        connect(b, &QToolButton::clicked, this, [this, name] { m_client->react(name); });
        reactRow->addWidget(b, reactIndex / 7, reactIndex % 7, Qt::AlignCenter);
        ++reactIndex;
    }
    for (int c = 0; c < 7; ++c) {
        reactRow->setColumnStretch(c, 1);     // equal columns
    }
    fxLayout->addLayout(reactRow);
    m_reactionNote = new QLabel;
    m_reactionNote->setWordWrap(true);
    m_reactionNote->setStyleSheet(QStringLiteral("color: palette(placeholder-text);"));
    fxLayout->addWidget(m_reactionNote);
    m_gestures = new QCheckBox(QStringLiteral("Hand gestures start reactions (a third AI model, about 0.2 CPU cores)"));
    connect(m_gestures, &QCheckBox::clicked, this, [this](bool on) { send(QStringLiteral("gestures"), on); });
    fxLayout->addWidget(m_gestures);
    m_centerStage = new QCheckBox(QStringLiteral("Center Stage: keep me framed (automatic zoom and pan)"));
    m_centerStage->setToolTip(QStringLiteral("Follows you smoothly when you move or the desk changes height. "
                                             "Only you are zoomed, the background image stays."));
    connect(m_centerStage, &QCheckBox::clicked, this, [this](bool on) { send(QStringLiteral("center_stage"), on); });
    fxLayout->addWidget(m_centerStage);
    m_portrait = new QCheckBox(QStringLiteral("Portrait look for the blurred room (depth of field, bokeh)"));
    m_portrait->setToolTip(QStringLiteral("With 'Blur the real room': the blur grows with the distance from you, bright "
                                          "spots turn into soft discs and there is no halo around you."));
    connect(m_portrait, &QCheckBox::clicked, this, [this](bool on) { send(QStringLiteral("portrait"), on); });
    fxLayout->addWidget(m_portrait);
    QList<SliderRow> fxRows = {
        {QStringLiteral("studio_light"), QStringLiteral("Studio light"), 0, 1, 0.05, 2,
         QStringLiteral("Brightens and evens out your face and dims the room a little. 0 = off.")},
        {QStringLiteral("center_stage_zoom"), QStringLiteral("Center Stage zoom"), 1.1, 2.5, 0.05, 2,
         QStringLiteral("How far Center Stage may zoom in.")},
        {QStringLiteral("soft_focus"), QStringLiteral("Soft focus"), 0, 1, 0.05, 2,
         QStringLiteral("Smooths the skin of your face a little; eyes, brows, glasses and hair stay sharp. 0 = off.")},
        {QStringLiteral("light_follow"), QStringLiteral("Light follows background"), 0, 1, 0.05, 2,
         QStringLiteral("The Litra light gets warmer for a warm scene, cooler for a cool one, and a little brighter "
                        "for a bright one. 0 = it only keeps your face as calibrated.")},
    };
    auto *fxSliders = new QWidget;
    buildSliders(fxSliders, fxRows, false);
    fxLayout->addWidget(fxSliders);
    {
        auto *row = new QHBoxLayout;
        auto *lbl = new QLabel(QStringLiteral("Low light (denoise, lift the shadows)"));
        row->addWidget(lbl);
        auto *ll = choiceBox(QStringLiteral("low_light"), {{QStringLiteral("auto"), QStringLiteral("Automatic: when it is dark")},
                                                           {QStringLiteral("on"), QStringLiteral("Always")},
                                                           {QStringLiteral("off"), QStringLiteral("Off")}});
        row->addWidget(ll, 1);
        fxLayout->addLayout(row);
    }
    {
        auto *row = new QHBoxLayout;
        auto *lbl = new QLabel(QStringLiteral("Show when my microphone is muted"));
        lbl->setToolTip(QStringLiteral("A small crossed-out microphone in the picture while the system microphone is muted "
                                       "(KDE's mic-mute key, the volume applet). A mute button inside Teams or Zoom is not "
                                       "visible to the system."));
        row->addWidget(lbl);
        row->addWidget(choiceBox(QStringLiteral("mute_indicator"), {{QStringLiteral("top-left"), QStringLiteral("Top left")},
                                                                     {QStringLiteral("top-right"), QStringLiteral("Top right")},
                                                                     {QStringLiteral("bottom-left"), QStringLiteral("Bottom left")},
                                                                     {QStringLiteral("bottom-right"), QStringLiteral("Bottom right")},
                                                                     {QStringLiteral("off"), QStringLiteral("Off")}}), 1);
        fxLayout->addLayout(row);
    }
    auto *shortcuts = new QPushButton(QIcon::fromTheme(QStringLiteral("preferences-desktop-keyboard-shortcut")),
                                      QStringLiteral("Keyboard shortcuts..."));
    shortcuts->setToolTip(QStringLiteral("Every reaction and effect can get a global shortcut: System Settings > Keyboard > "
                                         "Shortcuts > WebKam Studio."));
    connect(shortcuts, &QPushButton::clicked, this, [] {
        QProcess::startDetached(QStringLiteral("systemsettings"), {QStringLiteral("kcm_keys")});
    });
    fxLayout->addStretch();
    auto *scRow = new QHBoxLayout;
    scRow->addStretch();
    scRow->addWidget(shortcuts);
    fxLayout->addLayout(scRow);
    tabs->addTab(fxBox, Reactions::icon(QStringLiteral("\U0001F389"), 16), QStringLiteral("Effects"));
    tabs->addTab(buildPresentingTab(), QIcon::fromTheme(QStringLiteral("video-display")), QStringLiteral("Presenting"));
    tabs->addTab(buildScenesTab(), QIcon::fromTheme(QStringLiteral("bookmarks")), QStringLiteral("Scenes"));

    // ---- person detection
    auto *detBox = new QWidget;
    auto *detLayout = new QVBoxLayout(detBox);
    auto *modelRow = new QHBoxLayout;
    auto *modelLabelW = new QLabel(QStringLiteral("AI model"));
    modelLabelW->setMinimumWidth(190);
    modelRow->addWidget(modelLabelW);
    m_model = new QComboBox;
    m_model->setToolTip(QStringLiteral("The AI that finds you. It is combined with the comparison against the empty-room plates."));
    connect(m_model, &QComboBox::activated, this, [this](int i) { send(QStringLiteral("model"), m_model->itemData(i)); });
    modelRow->addWidget(m_model, 1);
    detLayout->addLayout(modelRow);
    m_veto = new QCheckBox(QStringLiteral("Chair filter (a second AI model, about 0.6 CPU cores)"));
    m_veto->setToolTip(QStringLiteral("The MediaPipe multiclass model knows hair, skin and clothes apart from everything else "
                                      "and removes what the first model wrongly keeps, like the office chair."));
    connect(m_veto, &QCheckBox::clicked, this, [this](bool on) {
        send(QStringLiteral("veto"), on ? QStringLiteral("multiclass") : QStringLiteral("off"));
    });
    detLayout->addWidget(m_veto);
    m_detectionNote = new QLabel;
    m_detectionNote->setWordWrap(true);
    m_detectionNote->setStyleSheet(QStringLiteral("color: palette(placeholder-text);"));
    m_detectionNote->setVisible(false);
    detLayout->addWidget(m_detectionNote);
    {
        auto *row = new QHBoxLayout;
        row->addWidget(boolBox(QStringLiteral("auto_quality"), QStringLiteral("Automatic quality"),
                               QStringLiteral("When the CPU cannot keep up (compiling, rendering), effects are lightened step by step "
                                              "so the picture stays fluid, and restored when there is room again.")));
        m_qualityLabel = new QLabel;
        m_qualityLabel->setStyleSheet(QStringLiteral("color: palette(placeholder-text);"));
        row->addWidget(m_qualityLabel, 1);
        detLayout->addLayout(row);
    }
    QList<SliderRow> detRows = {
        {QStringLiteral("veto_threshold"), QStringLiteral("Chair filter threshold"), 0.5, 0.99, 0.01, 2,
         QStringLiteral("How sure the chair filter must be that a pixel is background before it removes it. Lower removes more "
                        "(at some point also parts of you).")},
        {QStringLiteral("ml_weight"), QStringLiteral("AI weight"), 0, 5, 0.1, 1,
         QStringLiteral("How much the AI model counts against the comparison with the empty-room plate.")},
        {QStringLiteral("plate_weight"), QStringLiteral("Plate comparison weight"), 0, 5, 0.1, 1,
         QStringLiteral("How much the difference to the empty-room plate counts. Higher removes things that look like the wall "
                        "(but also dark clothes in front of dark furniture).")},
        {QStringLiteral("thresh_low"), QStringLiteral("Difference: background below"), 0, 80, 1, 0,
         QStringLiteral("Colour difference to the plate under which a pixel is surely background.")},
        {QStringLiteral("thresh_high"), QStringLiteral("Difference: you above"), 1, 120, 1, 0,
         QStringLiteral("Colour difference to the plate above which a pixel is surely you.")},
        {QStringLiteral("temporal"), QStringLiteral("Smoothing over time"), 0, 0.95, 0.05, 2,
         QStringLiteral("Calms flicker at the edges; too high makes fast movements trail.")},
        {QStringLiteral("edge_low"), QStringLiteral("Edge: background below"), 0, 0.95, 0.01, 2,
         QStringLiteral("Mask values below this become fully background (crisper, tighter edge).")},
        {QStringLiteral("edge_high"), QStringLiteral("Edge: you above"), 0.05, 1, 0.01, 2,
         QStringLiteral("Mask values above this become fully you.")},
        {QStringLiteral("keep_attached"), QStringLiteral("Keep what touches you"), 0, 0.5, 0.01, 2,
         QStringLiteral("Keeps things attached to you (headset, cup in hand) visible within this share of the width. 0 = off.")},
        {QStringLiteral("luma_weight"), QStringLiteral("Brightness weight"), 0, 5, 0.1, 1,
         QStringLiteral("Weight of brightness differences in the plate comparison."), true},
        {QStringLiteral("chroma_weight"), QStringLiteral("Colour weight"), 0, 5, 0.1, 1,
         QStringLiteral("Weight of colour differences in the plate comparison."), true},
        {QStringLiteral("noise_k"), QStringLiteral("Noise allowance"), 0, 6, 0.1, 1,
         QStringLiteral("Subtracts this many times the measured camera noise from the difference."), true},
        {QStringLiteral("shadow_weight"), QStringLiteral("Shadow weight"), 0, 1, 0.01, 2,
         QStringLiteral("How much darker-but-same-colour (your shadow on the wall) counts as difference."), true},
        {QStringLiteral("veto_motion"), QStringLiteral("Chair filter motion"), 0, 60, 1, 0,
         QStringLiteral("Pixels that changed more than this since the chair filter's frame are left alone (it runs ~3x/s)."), true},
        {QStringLiteral("guided_radius"), QStringLiteral("Edge filter radius"), 0, 16, 1, 0,
         QStringLiteral("Guided filter: snaps the mask edge to the image edges. 0 = off."), true},
        {QStringLiteral("guided_eps"), QStringLiteral("Edge filter smoothness"), 1, 500, 1, 0,
         QStringLiteral("Guided filter: higher follows only strong image edges."), true},
    };
    auto *detSliders = new QWidget;
    buildSliders(detSliders, detRows, false);
    detLayout->addWidget(detSliders);
    m_showAdvanced = new QCheckBox(QStringLiteral("Show advanced settings"));
    m_showAdvanced->setChecked(QSettings().value(QStringLiteral("showAdvanced"), false).toBool());
    detLayout->addWidget(m_showAdvanced);
    m_advancedBox = new QWidget;
    auto *advLayout = new QVBoxLayout(m_advancedBox);
    advLayout->setContentsMargins(0, 0, 0, 0);
    auto *advSliders = new QWidget;
    buildSliders(advSliders, detRows, true);
    advLayout->addWidget(advSliders);
    m_adaptive = new QCheckBox(QStringLiteral("Adapt the thresholds to the camera noise"));
    m_adaptive->setToolTip(QStringLiteral("Learns from frames where the AI and the plate agree and shifts the thresholds."));
    connect(m_adaptive, &QCheckBox::clicked, this, [this](bool on) { send(QStringLiteral("adaptive_thresholds"), on); });
    advLayout->addWidget(m_adaptive);
    detLayout->addWidget(m_advancedBox);
    m_advancedBox->setVisible(m_showAdvanced->isChecked());
    connect(m_showAdvanced, &QCheckBox::toggled, this, [this](bool on) {
        QSettings().setValue(QStringLiteral("showAdvanced"), on);
        m_advancedBox->setVisible(on);
    });
    detLayout->addStretch(1);         // rows stay together at the top, free space goes below
    tabs->addTab(detBox, QIcon::fromTheme(QStringLiteral("im-user")), QStringLiteral("Person detection"));
    tabs->setCurrentIndex(QSettings().value(QStringLiteral("tab"), 0).toInt());
    connect(tabs, &QTabWidget::currentChanged, this, [](int i) { QSettings().setValue(QStringLiteral("tab"), i); });
    m_rows += bgRows + fxRows + detRows;
    m_detRows = detRows;

    m_errors = new QLabel;
    m_errors->setWordWrap(true);
    m_errors->setStyleSheet(QStringLiteral("color: #e0584c;"));
    body->addWidget(m_errors);
    // a change the service refused (e.g. two sliders that contradict each other): say so here,
    // for 15 s; the sliders go back to the service's values with the next state anyway
    connect(m_client, &WebKamClient::failed, this, [this](const QString &msg) {
        m_failure = msg;
        fromState();
        QTimer::singleShot(15000, this, [this, msg] {
            if (m_failure == msg) {
                m_failure.clear();
                fromState();
            }
        });
    });

    // ---- buttons
    auto *buttons = new QHBoxLayout;
    auto *fromConfig = new QPushButton(QIcon::fromTheme(QStringLiteral("document-revert")), QStringLiteral("From config"));
    fromConfig->setToolTip(QStringLiteral("Back to the values in webkam-studio.toml (like systemctl --user reload webkam-studio)."));
    connect(fromConfig, &QPushButton::clicked, m_client, &WebKamClient::reload);
    auto *defaults = new QPushButton(QStringLiteral("Defaults"));
    defaults->setToolTip(QStringLiteral("Sets the detection sliders to WebKam Studio's built-in defaults (not the image or the model)."));
    connect(defaults, &QPushButton::clicked, this, &TunerWindow::setDefaults);
    auto *write = new QPushButton(QIcon::fromTheme(QStringLiteral("document-save")), QStringLiteral("Write to config..."));
    write->setToolTip(QStringLiteral("Writes the changed values into webkam-studio.toml so they are used at every start. "
                                     "Shows the changes first; comments stay, a backup is kept."));
    connect(write, &QPushButton::clicked, this, &TunerWindow::writeConfig);
    auto *close = new QPushButton(QStringLiteral("Close"));
    connect(close, &QPushButton::clicked, this, &QWidget::hide);
    buttons->addWidget(fromConfig);
    buttons->addWidget(defaults);
    buttons->addStretch();
    buttons->addWidget(write);
    buttons->addWidget(close);
    body->addLayout(buttons);

    // ---- wiring
    m_sendTimer->setSingleShot(true);
    m_sendTimer->setInterval(120);
    connect(m_sendTimer, &QTimer::timeout, this, &TunerWindow::flush);
    m_watchTimer = new QTimer(this);
    m_watchTimer->setInterval(1000);
    connect(m_watchTimer, &QTimer::timeout, this, &TunerWindow::watch);
    m_previewTimer->setInterval(33);   // ~30/s; a request is skipped while one is still underway
    connect(m_previewTimer, &QTimer::timeout, this, &TunerWindow::requestPreview);
    connect(m_client, &WebKamClient::stateChanged, this, &TunerWindow::fromState);
    connect(m_client, &WebKamClient::preview, this, [this](const QImage &img) {
        if (img.isNull()) {
            m_preview->setPixmap(QPixmap());
            if (m_client->status().value(QStringLiteral("camera_missing")).toBool()) {
                m_preview->setText(QStringLiteral("No camera found.\nIs the webcam plugged in? Unplug it and plug it in again - "
                                                  "WebKam Studio picks it up by itself."));
            } else {
                m_preview->setText(m_holdCamera->isChecked() ? QStringLiteral("Starting the camera...")
                                                             : QStringLiteral("Camera off: no app is using WebKam Studio right now."));
            }
        } else {
            m_previewImg = img.scaled(kPreviewW, kPreviewH, Qt::KeepAspectRatio, Qt::SmoothTransformation);
            showPreviewImage();
        }
    });
    connect(m_client, &WebKamClient::saved, this, [this](bool dryRun, const QString &file, const QStringList &changes, const QString &error) {
        if (!error.isEmpty()) {
            QMessageBox::warning(this, QStringLiteral("Write to config"), error);
            return;
        }
        if (changes.isEmpty()) {
            QMessageBox::information(this, QStringLiteral("Write to config"), QStringLiteral("%1 already has these values.").arg(file));
            return;
        }
        if (dryRun) {
            const auto answer = QMessageBox::question(this, QStringLiteral("Write to config"),
                                                      QStringLiteral("Change these values in %1?\n\n%2\n\nComments stay; a backup is kept.")
                                                          .arg(file, changes.join(QLatin1Char('\n'))));
            if (answer == QMessageBox::Yes) {
                m_client->save(false);
            }
        } else {
            QMessageBox::information(this, QStringLiteral("Write to config"),
                                     QStringLiteral("Written to %1:\n\n%2").arg(file, changes.join(QLatin1Char('\n'))));
        }
    });
    fromState();
}

void TunerWindow::buildSliders(QWidget *box, QList<SliderRow> &rows, bool advanced)
{
    auto *grid = new QGridLayout(box);
    grid->setContentsMargins(0, 0, 0, 0);
    int row = 0;
    for (SliderRow &r : rows) {
        if (r.advanced != advanced) {
            continue;
        }
        r.labelWidget = new QLabel(r.label);
        r.labelWidget->setToolTip(r.help);
        r.labelWidget->setMinimumWidth(190);    // same slider start in every group
        r.slider = new QSlider(Qt::Horizontal);
        r.slider->setRange(0, toSlider(r, r.max));
        r.slider->setToolTip(r.help);
        r.slider->setMinimumWidth(200);
        r.spin = new QDoubleSpinBox;
        r.spin->setRange(r.min, r.max);
        r.spin->setSingleStep(r.step);
        r.spin->setDecimals(r.decimals);
        r.spin->setToolTip(r.help);
        r.spin->setMinimumWidth(80);
        const QString key = r.key;
        QSlider *slider = r.slider;
        QDoubleSpinBox *spin = r.spin;
        const SliderRow copy = r;
        connect(slider, &QSlider::valueChanged, this, [this, key, spin, copy](int s) {
            if (m_updating) {
                return;
            }
            const double v = fromSlider(copy, s);
            m_updating = true;
            spin->setValue(v);
            m_updating = false;
            send(key, v);
        });
        connect(spin, &QDoubleSpinBox::valueChanged, this, [this, key, slider, copy](double v) {
            if (m_updating) {
                return;
            }
            m_updating = true;
            slider->setValue(toSlider(copy, v));
            m_updating = false;
            send(key, v);
        });
        grid->addWidget(r.labelWidget, row, 0);
        grid->addWidget(r.slider, row, 1);
        grid->addWidget(r.spin, row, 2);
        ++row;
    }
    grid->setColumnStretch(1, 1);
}

void TunerWindow::send(const QString &key, const QVariant &value)
{
    QVariant v = value;
    if (key == QStringLiteral("guided_radius")) {
        v = int(std::lround(value.toDouble()));
    }
    m_outgoing.insert(key, v);
    m_touched.insert(key, QDateTime::currentMSecsSinceEpoch());
    m_sendTimer->start();     // collect slider drags into one call
}

void TunerWindow::flush()
{
    if (m_outgoing.isEmpty()) {
        return;
    }
    m_client->set(m_outgoing);
    m_outgoing.clear();
}

QCheckBox *TunerWindow::boolBox(const QString &key, const QString &text, const QString &tip)
{
    auto *b = new QCheckBox(text);
    b->setToolTip(tip);
    connect(b, &QCheckBox::clicked, this, [this, key](bool on) { send(key, on); });
    m_binds.append({key, [b](const QJsonValue &v) { b->setChecked(v.toBool()); }});
    return b;
}

QComboBox *TunerWindow::choiceBox(const QString &key, const QList<QPair<QString, QString>> &items)
{
    auto *c = new QComboBox;
    for (const auto &it : items) {
        c->addItem(it.second, it.first);
    }
    connect(c, &QComboBox::activated, this, [this, c, key] {
        send(key, c->currentData().toString());
        flush();
    });
    m_binds.append({key, [c](const QJsonValue &v) {
                        if (!c->view()->isVisible()) {
                            c->setCurrentIndex(std::max(0, c->findData(v.toString())));
                        }
                    }});
    return c;
}

QLineEdit *TunerWindow::textBox(const QString &key, const QString &placeholder)
{
    auto *e = new QLineEdit;
    e->setPlaceholderText(placeholder);
    e->setMaxLength(80);
    connect(e, &QLineEdit::editingFinished, this, [this, e, key] {
        send(key, e->text());
        flush();
    });
    m_binds.append({key, [e](const QJsonValue &v) {
                        if (!e->hasFocus()) {
                            e->setText(v.toString());
                        }
                    }});
    return e;
}

// a button showing the colour (opens the colour dialog) and one that goes back to the default
QWidget *TunerWindow::colourBox(const QString &key, const QString &title)
{
    auto *w = new QWidget;
    auto *row = new QHBoxLayout(w);
    row->setContentsMargins(0, 0, 0, 0);
    auto *pick = new QPushButton;
    pick->setToolTip(QStringLiteral("Choose another colour"));
    auto *reset = new QPushButton(QIcon::fromTheme(QStringLiteral("edit-undo")), QStringLiteral("Default"));
    auto show = [pick](const QString &name) {
        const QColor c(name);
        if (!c.isValid() || pick->text() == name) {
            return;
        }
        QPixmap swatch(32, 16);
        swatch.fill(c);
        pick->setIconSize(swatch.size());
        pick->setIcon(swatch);
        pick->setText(name);
    };
    auto apply = [this, key, show](const QString &name) {
        show(name);
        send(key, name);
        flush();
    };
    connect(pick, &QPushButton::clicked, this, [this, pick, title, apply] {
        const QColor c = QColorDialog::getColor(QColor(pick->text()), this, title);
        if (c.isValid()) {
            apply(c.name());
        }
    });
    connect(reset, &QPushButton::clicked, this, [this, key, apply] {
        const QString def = m_client->state().value(QStringLiteral("defaults")).toObject().value(key).toString();
        if (!def.isEmpty()) {
            apply(def);
        }
    });
    row->addWidget(pick);
    row->addWidget(reset);
    row->addStretch();
    m_binds.append({key, [show](const QJsonValue &v) { show(v.toString()); }});
    return w;
}

QWidget *TunerWindow::buildPresentingTab()
{
    auto *page = new QWidget;
    auto *lay = new QVBoxLayout(page);

    // presenter overlay
    auto *pBox = new QGroupBox(QStringLiteral("Presenter overlay"));
    auto *pg = new QGridLayout(pBox);
    pg->addWidget(new QLabel(QStringLiteral("Mode")), 0, 0);
    pg->addWidget(choiceBox(QStringLiteral("presenter"),
                            {{QStringLiteral("off"), QStringLiteral("Off")},
                             {QStringLiteral("large"), QStringLiteral("Large: you in front of your screen")},
                             {QStringLiteral("small"), QStringLiteral("Small: your screen, you in a bubble")}}),
                  0, 1);
    pg->addWidget(new QLabel(QStringLiteral("Position")), 1, 0);
    pg->addWidget(choiceBox(QStringLiteral("presenter_position"),
                            {{QStringLiteral("bottom-right"), QStringLiteral("Bottom right")},
                             {QStringLiteral("bottom-left"), QStringLiteral("Bottom left")},
                             {QStringLiteral("bottom-center"), QStringLiteral("Bottom centre (large only)")},
                             {QStringLiteral("top-right"), QStringLiteral("Top right (bubble only)")},
                             {QStringLiteral("top-left"), QStringLiteral("Top left (bubble only)")}}),
                  1, 1);
    QList<SliderRow> pRows = {
        {QStringLiteral("presenter_size"), QStringLiteral("Your size (large)"), 0.3, 1.0, 0.05, 2,
         QStringLiteral("How big you are in front of the screen (part of the picture height).")},
        {QStringLiteral("bubble_size"), QStringLiteral("Bubble size (small)"), 0.15, 0.5, 0.01, 2,
         QStringLiteral("Diameter of the bubble (part of the picture height).")},
    };
    auto *pSliders = new QWidget;
    buildSliders(pSliders, pRows, false);
    pg->addWidget(pSliders, 2, 0, 1, 2);
    auto *choose = new QPushButton(QIcon::fromTheme(QStringLiteral("video-display")), QStringLiteral("Share another screen or window..."));
    choose->setToolTip(QStringLiteral("KDE asks once which screen or window to share and remembers it; this asks again."));
    connect(choose, &QPushButton::clicked, this, [this] { m_client->invoke(QStringLiteral("ChooseScreen")); });
    m_presenterState = new QLabel;
    m_presenterState->setWordWrap(true);
    m_presenterState->setStyleSheet(QStringLiteral("color: palette(placeholder-text);"));
    pg->addWidget(m_presenterState, 3, 0, 1, 2);
    auto *cr = new QHBoxLayout;
    auto *openWin = new QPushButton(QIcon::fromTheme(QStringLiteral("window-new")), QStringLiteral("Output window for screen sharing"));
    openWin->setToolTip(QStringLiteral("Opens a window with the presenter picture in full HD. Share that window in your call "
                                       "app's screen sharing - meanwhile the camera sends your normal picture."));
    connect(openWin, &QPushButton::clicked, this, &TunerWindow::openOutputWindow);
    cr->addWidget(openWin);
    cr->addStretch();
    cr->addWidget(choose);
    pg->addLayout(cr, 4, 0, 1, 2);
    auto *swLabel = new QLabel(QStringLiteral("While choosing a screen, show"));
    swLabel->setToolTip(QStringLiteral("A card like \"Be right back\" is shown while you pick another screen or window."));
    pg->addWidget(swLabel, 5, 0);
    pg->addWidget(textBox(QStringLiteral("switch_text"), QStringLiteral("One moment, please")), 5, 1);
    pg->addWidget(new QLabel(QStringLiteral("Second line")), 6, 0);
    pg->addWidget(textBox(QStringLiteral("switch_subtext"), QStringLiteral("empty = no second line")), 6, 1);
    pg->setColumnStretch(1, 1);
    lay->addWidget(pBox);

    // be right back
    auto *bBox = new QGroupBox(QStringLiteral("Be right back"));
    auto *bg = new QGridLayout(bBox);
    auto *brb = boolBox(QStringLiteral("brb"), QStringLiteral("Show it now"),
                        QStringLiteral("Hides you behind a card (or freezes the picture). Also a KDE shortcut and in the tray menu."));
    bg->addWidget(brb, 0, 0);
    bg->addWidget(choiceBox(QStringLiteral("brb_style"), {{QStringLiteral("card"), QStringLiteral("Card over the blurred background")},
                                                          {QStringLiteral("freeze"), QStringLiteral("Freeze the picture")}}),
                  0, 1);
    bg->addWidget(new QLabel(QStringLiteral("Text")), 1, 0);
    bg->addWidget(textBox(QStringLiteral("brb_text"), QStringLiteral("Be right back")), 1, 1);
    bg->addWidget(new QLabel(QStringLiteral("Second line")), 2, 0);
    auto *sub = textBox(QStringLiteral("brb_subtext"), QStringLiteral("empty = no second line"));
    sub->setToolTip(QStringLiteral("{time} becomes the time it started, e.g. \"since {time}\". Leave it empty for no second line."));
    bg->addWidget(sub, 2, 1);
    QList<SliderRow> bRows = {
        {QStringLiteral("brb_auto"), QStringLiteral("Automatically after (s)"), 0, 600, 5, 0,
         QStringLiteral("Shows it by itself when nobody has been seen for this long, and goes back when you return. 0 = never.")},
    };
    auto *bSliders = new QWidget;
    buildSliders(bSliders, bRows, false);
    bg->addWidget(bSliders, 3, 0, 1, 2);
    bg->setColumnStretch(1, 1);
    lay->addWidget(bBox);

    // lower third
    auto *lBox = new QGroupBox(QStringLiteral("Lower third (your name at the bottom)"));
    auto *lg = new QGridLayout(lBox);
    lg->addWidget(new QLabel(QStringLiteral("Name")), 0, 0);
    lg->addWidget(textBox(QStringLiteral("lower_third_name"), QStringLiteral("Your name")), 0, 1);
    lg->addWidget(new QLabel(QStringLiteral("Second line")), 1, 0);
    lg->addWidget(textBox(QStringLiteral("lower_third_title"), QStringLiteral("Role, company (optional)")), 1, 1);
    auto *show = new QPushButton(QIcon::fromTheme(QStringLiteral("view-visible")), QStringLiteral("Show now"));
    connect(show, &QPushButton::clicked, this, [this] { m_client->react(QStringLiteral("lower_third")); });
    auto *lr = new QHBoxLayout;
    lr->addWidget(boolBox(QStringLiteral("lower_third_auto"), QStringLiteral("Show it each time the camera starts")));
    lr->addWidget(boolBox(QStringLiteral("lower_third_always"), QStringLiteral("Keep it shown"),
                          QStringLiteral("It slides in once and stays as long as the camera is on.")));
    lr->addStretch();
    lr->addWidget(show);
    lg->addWidget(new QLabel(QStringLiteral("Line colour")), 2, 0);
    lg->addWidget(colourBox(QStringLiteral("lower_third_color"), QStringLiteral("Colour of the line")), 2, 1);
    lg->addLayout(lr, 3, 0, 1, 2);
    lg->setColumnStretch(1, 1);
    lay->addWidget(lBox);
    // recording
    auto *rBox = new QGroupBox(QStringLiteral("Record a clip"));
    auto *rg = new QHBoxLayout(rBox);
    m_recordButton = new QPushButton(QIcon::fromTheme(QStringLiteral("media-record")), QStringLiteral("Record"));
    m_recordButton->setToolTip(QStringLiteral("Records what others would see - the output window's picture while it shows "
                                              "the presenter overlay, else the camera picture - as an MP4 in your Videos folder. "
                                              "Also in the tray menu and as a KDE shortcut."));
    connect(m_recordButton, &QPushButton::clicked, this, [this] { m_client->record(QStringLiteral("toggle")); });
    m_recordLabel = new QLabel;
    m_recordLabel->setStyleSheet(QStringLiteral("color: palette(placeholder-text);"));
    rg->addWidget(m_recordButton);
    rg->addWidget(m_recordLabel, 1);
    rg->addWidget(boolBox(QStringLiteral("record_audio"), QStringLiteral("With my microphone")));
    lay->addWidget(rBox);
    lay->addStretch();
    m_rows += pRows + bRows;
    return page;
}

QWidget *TunerWindow::buildScenesTab()
{
    auto *page = new QWidget;
    auto *lay = new QVBoxLayout(page);
    auto *intro = new QLabel(QStringLiteral("A scene keeps the look: background, effects, light, presenting. Apply it here, from "
                                            "the tray menu or with a KDE shortcut - or let it switch on by itself when a "
                                            "certain app starts using the camera."));
    intro->setWordWrap(true);
    lay->addWidget(intro);
    m_scenes = new QListWidget;
    m_scenes->setIconSize(QSize(64, 36));
    lay->addWidget(m_scenes, 1);
    {
        auto *pBox = new QGroupBox(QStringLiteral("Standing or sitting (height-adjustable desk)"));
        auto *pg = new QGridLayout(pBox);
        auto sceneCombo = [this](const QString &key) {
            auto *c = new QComboBox;
            connect(c, &QComboBox::activated, this, [this, c, key] { send(key, c->currentData().toString()); flush(); });
            m_binds.append({key, [c](const QJsonValue &v) {
                                const int i = c->findData(v.toString());
                                c->setCurrentIndex(std::max(0, i));
                            }});
            return c;
        };
        m_sitScene = sceneCombo(QStringLiteral("sitting_scene"));
        m_standScene = sceneCombo(QStringLiteral("standing_scene"));
        pg->addWidget(new QLabel(QStringLiteral("When I sit down")), 0, 0);
        pg->addWidget(m_sitScene, 0, 1);
        pg->addWidget(new QLabel(QStringLiteral("When I stand up")), 1, 0);
        pg->addWidget(m_standScene, 1, 1);
        m_postureLabel = new QLabel;
        m_postureLabel->setWordWrap(true);
        m_postureLabel->setStyleSheet(QStringLiteral("color: palette(placeholder-text);"));
        m_postureLabel->setToolTip(QStringLiteral("Seen from the room behind you: it moves in the picture with the desk height. "
                                                  "Compared with the empty-room pictures from the desk sweep (capture-sweep)."));
        pg->addWidget(m_postureLabel, 2, 0, 1, 2);
        pg->setColumnStretch(1, 1);
        lay->addWidget(pBox);
    }
    connect(m_scenes, &QListWidget::itemDoubleClicked, this, [this] {
        if (!selectedScene().isEmpty()) {
            m_client->invoke(QStringLiteral("ApplyScene"), {selectedScene()});
        }
    });
    auto *row = new QHBoxLayout;
    auto *apply = new QPushButton(QIcon::fromTheme(QStringLiteral("dialog-ok-apply")), QStringLiteral("Apply"));
    auto *saveNew = new QPushButton(QIcon::fromTheme(QStringLiteral("list-add")), QStringLiteral("Save current as..."));
    auto *update = new QPushButton(QIcon::fromTheme(QStringLiteral("document-save")), QStringLiteral("Update"));
    update->setToolTip(QStringLiteral("Replace the selected scene with the current settings (its apps stay)."));
    auto *apps = new QPushButton(QIcon::fromTheme(QStringLiteral("applications-other")), QStringLiteral("Apps..."));
    apps->setToolTip(QStringLiteral("Apps that switch this scene on when they start using the camera."));
    auto *del = new QPushButton(QIcon::fromTheme(QStringLiteral("edit-delete")), QStringLiteral("Delete"));
    for (auto *b : {apply, saveNew, update, apps, del}) {
        row->addWidget(b);
    }
    lay->addLayout(row);
    auto scenesObj = [this] { return m_client->state().value(QStringLiteral("scenes")).toObject(); };
    auto appsOf = [scenesObj](const QString &name) {
        QStringList l;
        for (const QJsonValue &v : scenesObj().value(name).toObject().value(QStringLiteral("apps")).toArray()) {
            l << v.toString();
        }
        return l;
    };
    auto save = [this](const QString &name, const QStringList &appList) {
        m_client->invoke(QStringLiteral("SaveScene"),
                         {QString::fromUtf8(QJsonDocument(QJsonObject{{QStringLiteral("name"), name},
                                                                      {QStringLiteral("apps"), QJsonArray::fromStringList(appList)}})
                                                .toJson(QJsonDocument::Compact))});
    };
    connect(apply, &QPushButton::clicked, this, [this] {
        if (!selectedScene().isEmpty()) {
            m_client->invoke(QStringLiteral("ApplyScene"), {selectedScene()});
        }
    });
    connect(saveNew, &QPushButton::clicked, this, [this, save] {
        bool ok = false;
        const QString name = QInputDialog::getText(this, QStringLiteral("Save scene"), QStringLiteral("Name of the scene:"),
                                                   QLineEdit::Normal, QString(), &ok).trimmed();
        if (ok && !name.isEmpty()) {
            save(name, {});
        }
    });
    connect(update, &QPushButton::clicked, this, [this, save, appsOf] {
        const QString name = selectedScene();
        if (!name.isEmpty()
            && QMessageBox::question(this, QStringLiteral("Update scene"), QStringLiteral("Replace '%1' with the current settings?").arg(name))
                == QMessageBox::Yes) {
            save(name, appsOf(name));
        }
    });
    connect(apps, &QPushButton::clicked, this, [this, save, appsOf] {
        const QString name = selectedScene();
        if (name.isEmpty()) {
            return;
        }
        QStringList known;
        for (const QJsonValue &v : m_client->state().value(QStringLiteral("known_apps")).toArray()) {
            known << v.toString();
        }
        bool ok = false;
        const QString text = QInputDialog::getText(
            this, QStringLiteral("Apps for '%1'").arg(name),
            QStringLiteral("When one of these apps starts using the camera, '%1' is switched on.\n"
                           "Separate with commas; part of the name is enough (e.g. teams, zoom, obs).\n\n"
                           "Apps seen using WebKam Studio so far: %2")
                .arg(name, known.isEmpty() ? QStringLiteral("none yet") : known.join(QStringLiteral(", "))),
            QLineEdit::Normal, appsOf(name).join(QStringLiteral(", ")), &ok);
        if (ok) {
            QStringList list;
            for (const QString &x : text.split(QLatin1Char(','))) {
                if (!x.trimmed().isEmpty()) {
                    list << x.trimmed();
                }
            }
            save(name, list);
        }
    });
    connect(del, &QPushButton::clicked, this, [this] {
        const QString name = selectedScene();
        if (!name.isEmpty()
            && QMessageBox::question(this, QStringLiteral("Delete scene"), QStringLiteral("Delete the scene '%1'?").arg(name)) == QMessageBox::Yes) {
            m_client->invoke(QStringLiteral("DeleteScene"), {name});
        }
    });
    connect(m_client, &WebKamClient::actionFailed, this, [this](const QString &msg) {
        QMessageBox::warning(this, QStringLiteral("WebKam Studio"), msg);
    });
    return page;
}

QString TunerWindow::selectedScene() const
{
    const QListWidgetItem *it = m_scenes ? m_scenes->currentItem() : nullptr;
    return it ? it->data(Qt::UserRole).toString() : QString();
}

void TunerWindow::updateScenes()
{
    const QJsonObject scenes = m_client->state().value(QStringLiteral("scenes")).toObject();
    const QString active = m_client->state().value(QStringLiteral("scene")).toString();
    const QString key = QString::fromUtf8(QJsonDocument(scenes).toJson(QJsonDocument::Compact)) + active;
    if (key == m_scenesKey) {
        return;
    }
    const QJsonObject set = m_client->settings();
    for (auto [combo, k] : {std::pair{m_sitScene, QStringLiteral("sitting_scene")}, std::pair{m_standScene, QStringLiteral("standing_scene")}}) {
        if (!combo) {
            continue;
        }
        const QSignalBlocker block(combo);
        combo->clear();
        combo->addItem(QStringLiteral("Nothing (keep everything)"), QString());
        for (auto it = scenes.begin(); it != scenes.end(); ++it) {
            combo->addItem(QStringLiteral("Scene: ") + it.key(), it.key());
        }
        combo->setCurrentIndex(std::max(0, combo->findData(set.value(k).toString())));
    }
    m_scenesKey = key;
    const QString keep = selectedScene();
    m_scenes->clear();
    for (auto it = scenes.begin(); it != scenes.end(); ++it) {
        const QJsonObject sc = it.value().toObject();
        QStringList apps;
        for (const QJsonValue &v : sc.value(QStringLiteral("apps")).toArray()) {
            apps << v.toString();
        }
        QString text = it.key();
        if (it.key() == active) {
            text += QStringLiteral("   (active)");
        }
        if (!apps.isEmpty()) {
            text += QStringLiteral("\n    automatically for: ") + apps.join(QStringLiteral(", "));
        }
        auto *item = new QListWidgetItem(QIcon(Backgrounds::thumbnail(sc.value(QStringLiteral("replace")).toString(), QSize(64, 36))), text);
        item->setData(Qt::UserRole, it.key());
        if (it.key() == active) {
            QFont f = item->font();
            f.setBold(true);
            item->setFont(f);
        }
        m_scenes->addItem(item);
        if (it.key() == keep) {
            m_scenes->setCurrentItem(item);
        }
    }
    if (scenes.isEmpty()) {
        auto *item = new QListWidgetItem(QStringLiteral("No scenes yet: set things up, then 'Save current as...'."));
        item->setFlags(Qt::NoItemFlags);
        m_scenes->addItem(item);
    }
}

void TunerWindow::updateGallery(const QString &current)
{
    const QList<Backgrounds::Entry> entries = Backgrounds::choices(m_client->state());
    QStringList keyParts{current};
    for (const auto &e : entries) {
        keyParts << e.spec + (e.recent ? QStringLiteral("*") : QString());
    }
    const QString key = keyParts.join(QLatin1Char('|'));
    if (key == m_galleryKey) {
        return;     // unchanged: don't rebuild (keeps the scroll position, no flicker)
    }
    m_galleryKey = key;
    while (QLayoutItem *it = m_galleryGrid->takeAt(0)) {
        delete it->widget();
        delete it;
    }
    int n = 0;
    QToolButton *selected = nullptr;
    auto tile = [&](const QIcon &icon, const QString &text, const QString &tip) {
        auto *b = new QToolButton;
        b->setToolButtonStyle(Qt::ToolButtonTextUnderIcon);
        b->setIconSize(kThumb);
        b->setIcon(icon);
        b->setText(b->fontMetrics().elidedText(text, Qt::ElideRight, kThumb.width()));
        b->setToolTip(tip);
        b->setFixedSize(kTile);
        b->setAutoRaise(true);
        m_galleryGrid->addWidget(b, n / kColumns, n % kColumns);
        ++n;
        return b;
    };
    for (const auto &e : entries) {
        const QString spec = e.spec;
        const bool isCurrent = spec == current || QFileInfo(spec).fileName() == current;
        QString tip = Backgrounds::label(spec);
        if (spec != QStringLiteral("blur")) {
            tip = spec + (e.recent ? QStringLiteral("\n(recently used)") : QString())
                + (isCurrent ? QString() : QStringLiteral("\nRight-click to remove it from this list"));
        }
        QToolButton *b = tile(QIcon(Backgrounds::thumbnail(spec, kThumb)), Backgrounds::label(spec), tip);
        b->setCheckable(true);
        if (isCurrent) {
            b->setChecked(true);
            selected = b;
        }
        connect(b, &QToolButton::clicked, this, [this, b, spec] {
            b->setChecked(true);
            send(QStringLiteral("replace"), spec);
            flush();
        });
        if (spec != QStringLiteral("blur")) {
            b->setContextMenuPolicy(Qt::CustomContextMenu);
            const bool inFolder = !e.recent;
            connect(b, &QToolButton::customContextMenuRequested, this, [this, b, spec, isCurrent, inFolder](const QPoint &pos) {
                QMenu menu;
                QAction *a = menu.addAction(QIcon::fromTheme(QStringLiteral("edit-clear-history")),
                                            inFolder ? QStringLiteral("Hide from this list (the file stays)") : QStringLiteral("Remove from this list"),
                                            this, [this, spec] {
                                                Backgrounds::forget(spec);
                                                m_galleryKey.clear();
                                                QTimer::singleShot(0, this, &TunerWindow::fromState);
                                            });
                if (isCurrent) {
                    a->setEnabled(false);
                    a->setText(QStringLiteral("In use - choose another background first"));
                }
                menu.exec(b->mapToGlobal(pos));
            });
        }
    }
    connect(tile(QIcon::fromTheme(QStringLiteral("document-open")), QStringLiteral("Other image..."),
                 QStringLiteral("Choose any image file")),
            &QToolButton::clicked, this, &TunerWindow::chooseImageFile);
    connect(tile(QIcon::fromTheme(QStringLiteral("color-picker")), QStringLiteral("Solid colour..."),
                 QStringLiteral("A plain colour background")),
            &QToolButton::clicked, this, &TunerWindow::chooseColour);
    m_galleryGrid->setRowStretch((n + kColumns - 1) / kColumns, 1);
    if (selected) {
        QTimer::singleShot(0, this, [this, selected] { m_galleryScroll->ensureWidgetVisible(selected); });
    }
}

void TunerWindow::chooseImageFile()
{
    const QString file = QFileDialog::getOpenFileName(
        this, QStringLiteral("Background image or video"), QString(),
        QStringLiteral("Images and videos (*.jpg *.jpeg *.png *.webp *.bmp *.gif *.mp4 *.m4v *.mkv *.webm *.mov *.avi *.ogv);;"
                       "Images (*.jpg *.jpeg *.png *.webp *.bmp *.gif);;Videos (*.mp4 *.m4v *.mkv *.webm *.mov *.avi *.ogv)"));
    if (!file.isEmpty()) {
        send(QStringLiteral("replace"), file);
        flush();
    } else {
        fromState();
    }
}

void TunerWindow::chooseColour()
{
    QString cur = m_client->status().value(QStringLiteral("image")).toString();
    const QColor c = QColorDialog::getColor(cur.startsWith(QLatin1Char('#')) ? QColor(cur) : QColor(40, 60, 80), this,
                                            QStringLiteral("Background colour"));
    if (c.isValid()) {
        send(QStringLiteral("replace"), c.name());
        flush();
    } else {
        fromState();
    }
}

void TunerWindow::fromState()
{
    const bool on = m_client->connected();
    m_offline->setVisible(!on);
    m_startService->setVisible(!on);
    m_body->setEnabled(on);
    if (!on) {
        m_status->clear();
        m_preview->setPixmap(QPixmap());
        m_preview->setText(QString());
        return;
    }
    const QJsonObject s = m_client->settings();
    const qint64 now = QDateTime::currentMSecsSinceEpoch();
    auto fresh = [&](const QString &k) { return now - m_touched.value(k, 0) > kTouchHoldMs && !m_outgoing.contains(k); };
    m_updating = true;
    for (SliderRow &r : m_rows) {
        if (!fresh(r.key) || r.slider->isSliderDown()) {
            continue;
        }
        const double v = s.value(r.key).toDouble();
        r.slider->setValue(toSlider(r, v));
        r.spin->setValue(v);
    }
    {
        const QString img = m_client->status().value(QStringLiteral("image")).toString();
        Backgrounds::remember(img);         // the history follows whatever is in use, however it was chosen
        if (fresh(QStringLiteral("replace"))) {
            updateGallery(img);
        }
    }
    if (fresh(QStringLiteral("model")) && !m_model->view()->isVisible()) {
        m_model->clear();
        const QJsonObject models = m_client->state().value(QStringLiteral("models")).toObject();
        for (auto it = models.begin(); it != models.end(); ++it) {
            if (it.value().toBool()) {
                m_model->addItem(modelLabel(it.key()), it.key());
            }
        }
        m_model->setCurrentIndex(m_model->findData(s.value(QStringLiteral("model")).toString()));
    }
    if (fresh(QStringLiteral("veto"))) {
        m_veto->setChecked(s.value(QStringLiteral("veto")).toString() != QStringLiteral("off"));
    }
    if (fresh(QStringLiteral("adaptive_thresholds"))) {
        m_adaptive->setChecked(s.value(QStringLiteral("adaptive_thresholds")).toBool());
    }
    for (auto [box, key] : {std::pair{m_centerStage, "center_stage"}, {m_portrait, "portrait"}, {m_gestures, "gestures"}}) {
        if (fresh(QLatin1String(key))) {
            box->setChecked(s.value(QLatin1String(key)).toBool());
        }
    }
    {
        QStringList lines;
        const QJsonObject help = m_client->state().value(QStringLiteral("gesture_help")).toObject();
        for (const Reactions::Reaction &r : Reactions::all()) {
            if (help.contains(r.name)) {
                lines << QStringLiteral("%1 %2: %3").arg(r.emoji, r.label, help.value(r.name).toString());
            }
        }
        m_gestures->setToolTip(QStringLiteral("Hold the gesture still for about half a second:\n") + lines.join(QLatin1Char('\n')));
        const QJsonObject st = m_client->status();
        QString note;
        if (!st.value(QStringLiteral("camera_on")).toBool()) {
            note = QStringLiteral("Reactions play while the camera is on.");
        } else if (m_gestures->isChecked()) {
            const QString seen = st.value(QStringLiteral("gesture_seen")).toString();
            note = seen.isEmpty() ? QStringLiteral("Gestures: watching for a hand sign (tooltip above shows which).")
                                  : QStringLiteral("Gestures: I see %1.").arg(QString(seen).replace(QLatin1Char('_'), QLatin1Char(' ')).toLower());
        }
        m_reactionNote->setText(note);
        m_reactionNote->setVisible(!note.isEmpty());
    }
    m_updating = false;

    // only the sliders that matter for the current choice
    const QString img = m_client->status().value(QStringLiteral("image")).toString();
    // AI alone (segmenter = "ml" in webkam-studio.toml): no plate comparison, so its settings do
    // nothing; with a matting model (RVM) its own edges are used, so the edge settings neither
    const QString detection = m_client->status().value(QStringLiteral("detection")).toString();
    const bool plates = detection != QStringLiteral("ml") && detection != QStringLiteral("matte");
    const bool edges = detection != QStringLiteral("matte");
    static const QStringList plateKeys = {
        QStringLiteral("ml_weight"), QStringLiteral("plate_weight"), QStringLiteral("thresh_low"),
        QStringLiteral("thresh_high"), QStringLiteral("keep_attached"), QStringLiteral("luma_weight"),
        QStringLiteral("chroma_weight"), QStringLiteral("noise_k"), QStringLiteral("shadow_weight")};
    static const QStringList edgeKeys = {
        QStringLiteral("edge_low"), QStringLiteral("edge_high"), QStringLiteral("guided_radius"),
        QStringLiteral("guided_eps")};
    m_veto->setEnabled(plates);
    m_adaptive->setEnabled(plates);
    if (detection == QStringLiteral("matte")) {
        m_detectionNote->setText(QStringLiteral(
            "AI alone with Robust Video Matting: its own edges are used, so the plate, chair filter and edge settings "
            "have no effect. To use them, set segmenter = \"hybrid\" in webkam-studio.toml and restart WebKam Studio."));
    } else if (detection == QStringLiteral("ml")) {
        m_detectionNote->setText(QStringLiteral(
            "AI alone: no comparison with the empty-room plates, so the plate and chair filter settings have no effect. "
            "To use them, set segmenter = \"hybrid\" in webkam-studio.toml and restart WebKam Studio."));
    }
    m_detectionNote->setVisible(!plates);
    for (SliderRow &r : m_rows) {
        bool enabled = true;
        if (r.key == QStringLiteral("image_blur")) {
            enabled = img != QStringLiteral("blur") && !img.startsWith(QLatin1Char('#'));
        } else if (r.key == QStringLiteral("blur")) {
            enabled = img == QStringLiteral("blur");
        } else if (plateKeys.contains(r.key)) {
            enabled = plates;
        } else if (edgeKeys.contains(r.key)) {
            enabled = edges;
        } else if (r.key.startsWith(QStringLiteral("veto_"))) {
            enabled = plates && m_veto->isChecked();
        } else if (r.key == QStringLiteral("center_stage_zoom")) {
            enabled = m_centerStage->isChecked();
        }
        r.labelWidget->setEnabled(enabled);
        r.slider->setEnabled(enabled);
        r.spin->setEnabled(enabled);
    }
    m_portrait->setEnabled(img == QStringLiteral("blur"));
    if (m_timeLabel) {
        QStringList parts;
        for (const QJsonValue &v : s.value(QStringLiteral("time_backgrounds")).toArray()) {
            const QString x = v.toString();
            const int eq = x.indexOf(QLatin1Char('='));
            parts << x.left(eq) + QLatin1Char(' ') + Backgrounds::label(x.mid(eq + 1));
        }
        m_timeLabel->setText(parts.isEmpty() ? QStringLiteral("Off: the background only changes when you pick another.")
                                             : parts.join(QStringLiteral(" · ")));
    }
    m_updating = true;
    for (const auto &b : std::as_const(m_binds)) {
        if (fresh(b.first)) {
            b.second(s.value(b.first));
        }
    }
    m_updating = false;
    updateScenes();
    {
        const QJsonObject st = m_client->status();
        static const QHash<QString, QString> presenterText = {
            {QStringLiteral("off"), QString()},
            {QStringLiteral("starting"), QStringLiteral("Starting screen sharing...")},
            {QStringLiteral("waiting for you"), QStringLiteral("Choose the screen or window in KDE's dialog.")},
            {QStringLiteral("running"), QStringLiteral("Sharing your screen.")},
            {QStringLiteral("cancelled"), QStringLiteral("Screen sharing was cancelled - choose a mode again to retry.")},
            {QStringLiteral("failed"), QStringLiteral("Screen sharing failed - see the errors below.")}};
        QString ps = presenterText.value(st.value(QStringLiteral("presenter_state")).toString());
        if (ps.isEmpty() && s.value(QStringLiteral("presenter")).toString() != QStringLiteral("off")) {
            ps = QStringLiteral("Starts when the camera is on.");
        }
        m_presenterState->setText(ps);
        const int q = st.value(QStringLiteral("quality_level")).toInt();
        m_qualityLabel->setText(!st.value(QStringLiteral("camera_on")).toBool() ? QString()
                                : q == 0 ? QStringLiteral("full quality (effects %1 ms per frame)").arg(st.value(QStringLiteral("compose_ms")).toDouble(), 0, 'f', 0)
                                : q == 1 ? QStringLiteral("lightened: low light and gestures reduced")
                                         : QStringLiteral("lightest: also no light wrap, portrait blur, chair filter"));
    }
    {
        const QString kind = m_client->status().value(QStringLiteral("image_kind")).toString();
        m_bgPaused->setVisible(kind == QStringLiteral("video") || kind == QStringLiteral("animated"));
        if (fresh(QStringLiteral("background_paused"))) {
            m_bgPaused->setChecked(s.value(QStringLiteral("background_paused")).toBool());
        }
    }
    QStringList errs;
    if (!m_failure.isEmpty()) {
        errs << QStringLiteral("Not applied: ") + m_failure;
    }
    for (const QJsonValue &v : m_client->state().value(QStringLiteral("errors")).toArray()) {
        errs << v.toString();
    }
    m_errors->setText(errs.join(QLatin1Char('\n')));
    m_errors->setVisible(!errs.isEmpty());
    updateStatus();
}

void TunerWindow::updateStatus()
{
    const QJsonObject st = m_client->status();
    QStringList parts;
    if (!st.value(QStringLiteral("camera_on")).toBool()) {
        parts << QStringLiteral("Camera off (no app is using WebKam Studio)");
    } else {
        if (!st.value(QStringLiteral("apps")).toBool()) {
            parts << QStringLiteral("Camera on for this preview only");
        }
        const QJsonArray client = st.value(QStringLiteral("client")).toArray();
        if (client.size() >= 2) {
            parts << QStringLiteral("To apps: %1×%2").arg(client[0].toInt()).arg(client[1].toInt());
        }
        parts << QStringLiteral("%1 fps").arg(st.value(QStringLiteral("fps")).toDouble(), 0, 'f', 1)
              << QStringLiteral("segmentation %1 ms").arg(st.value(QStringLiteral("segmentation_ms")).toDouble(), 0, 'f', 1);
        const QString seg = st.value(QStringLiteral("segmenter")).toString();
        const QStringList w = seg.split(QLatin1Char(' '));
        if (w.size() > 1) {
            parts << QStringLiteral("plate %1").arg(w[1]);
        }
        const QJsonObject light = st.value(QStringLiteral("light")).toObject();
        if (light.value(QStringLiteral("on")).toBool()) {
            parts << QStringLiteral("light %1% %2 K").arg(light.value(QStringLiteral("brightness")).toInt())
                                                     .arg(light.value(QStringLiteral("temperature")).toInt());
        }
    }
    const QString model = st.value(QStringLiteral("model_in_use")).toString();
    if (!model.isEmpty()) {
        parts << QStringLiteral("model %1%2").arg(model, st.value(QStringLiteral("veto_active")).toBool() ? QStringLiteral(" + chair filter") : QString());
    }
    if (st.value(QStringLiteral("mic_muted")).toBool()) {
        parts << QStringLiteral("microphone muted");
    }
    if (st.value(QStringLiteral("recording")).isObject()) {
        const int sec = int(st.value(QStringLiteral("recording")).toObject().value(QStringLiteral("seconds")).toDouble());
        parts << QStringLiteral("● recording %1:%2").arg(sec / 60).arg(sec % 60, 2, 10, QLatin1Char('0'));
    }
    m_status->setText(parts.join(QStringLiteral(" · ")));
    updateRecording();
    updatePosture();
}

void TunerWindow::updateRecording()
{
    if (!m_recordButton) {
        return;
    }
    const QJsonValue r = m_client->status().value(QStringLiteral("recording"));
    if (r.isObject()) {
        const QJsonObject o = r.toObject();
        const int sec = int(o.value(QStringLiteral("seconds")).toDouble());
        m_recordButton->setText(QStringLiteral("Stop"));
        m_recordButton->setIcon(QIcon::fromTheme(QStringLiteral("media-playback-stop")));
        m_recordLabel->setText(QStringLiteral("● %1:%2 · %3 → %4")
                                   .arg(sec / 60).arg(sec % 60, 2, 10, QLatin1Char('0'))
                                   .arg(o.value(QStringLiteral("source")).toString() == QStringLiteral("window")
                                            ? QStringLiteral("output window") : QStringLiteral("camera picture"),
                                        QFileInfo(o.value(QStringLiteral("file")).toString()).fileName()));
    } else {
        m_recordButton->setText(QStringLiteral("Record"));
        m_recordButton->setIcon(QIcon::fromTheme(QStringLiteral("media-record")));
        m_recordLabel->setText(QStringLiteral("Saved to your Videos folder."));
    }
}

void TunerWindow::updatePosture()
{
    if (!m_postureLabel) {
        return;
    }
    const QJsonObject st = m_client->status();
    const QString p = st.value(QStringLiteral("posture")).toString();
    if (st.value(QStringLiteral("posture")).isNull() || p.isEmpty()) {
        m_postureLabel->setText(QStringLiteral("Needs the empty-room pictures from the desk sweep (capture-sweep)."));
    } else if (p == QStringLiteral("unknown")) {
        m_postureLabel->setText(QStringLiteral("Not known yet: it looks while the camera is on."));
    } else {
        m_postureLabel->setText(QStringLiteral("Now: %1 for %2 min (desk level %3 of 0–%4; standing from %5).")
                                    .arg(p == QStringLiteral("standing") ? QStringLiteral("standing") : QStringLiteral("sitting"))
                                    .arg(int(st.value(QStringLiteral("posture_minutes")).toDouble()))
                                    .arg(st.value(QStringLiteral("desk_level")).toInt())
                                    .arg(st.value(QStringLiteral("desk_levels")).toInt() - 1)
                                    .arg(st.value(QStringLiteral("standing_from")).toInt()));
    }
}

void TunerWindow::editTimeBackgrounds()
{
    QStringList entries;
    for (const QJsonValue &v : m_client->settings().value(QStringLiteral("time_backgrounds")).toArray()) {
        entries << v.toString();
    }
    QDialog dlg(this);
    dlg.setWindowTitle(QStringLiteral("Backgrounds by time of day"));
    auto *lay = new QVBoxLayout(&dlg);
    auto *intro = new QLabel(QStringLiteral("At each of these times the background switches by itself. A background you pick by "
                                            "hand stays until the next time comes. Pick a background in the window first, then "
                                            "add it here with its time."));
    intro->setWordWrap(true);
    lay->addWidget(intro);
    auto *list = new QListWidget;
    list->setIconSize(QSize(64, 36));
    lay->addWidget(list, 1);
    auto fill = [list](QStringList e) {
        e.sort();
        list->clear();
        for (const QString &x : e) {
            const int eq = x.indexOf(QLatin1Char('='));
            const QString spec = x.mid(eq + 1);
            auto *it = new QListWidgetItem(QIcon(Backgrounds::thumbnail(spec, QSize(64, 36))),
                                           x.left(eq) + QStringLiteral("   ") + Backgrounds::label(spec));
            it->setData(Qt::UserRole, x);
            list->addItem(it);
        }
    };
    fill(entries);
    auto *row = new QHBoxLayout;
    auto *time = new QTimeEdit(QTime::currentTime());
    time->setDisplayFormat(QStringLiteral("HH:mm"));
    auto *add = new QPushButton(QIcon::fromTheme(QStringLiteral("list-add")), QStringLiteral("Add the current background at"));
    auto *del = new QPushButton(QIcon::fromTheme(QStringLiteral("list-remove")), QStringLiteral("Remove"));
    row->addWidget(add);
    row->addWidget(time);
    row->addStretch();
    row->addWidget(del);
    lay->addLayout(row);
    connect(add, &QPushButton::clicked, &dlg, [this, &entries, time, fill] {
        // (the setting is empty while the default background is used: then the background in use)
        QString spec = m_client->settings().value(QStringLiteral("replace")).toString();
        if (spec.isEmpty()) {
            spec = m_client->status().value(QStringLiteral("image")).toString();
        }
        if (spec.isEmpty()) {
            return;
        }
        const QString t = time->time().toString(QStringLiteral("HH:mm"));
        entries.erase(std::remove_if(entries.begin(), entries.end(),
                                     [&t](const QString &x) { return x.startsWith(t + QLatin1Char('=')); }),
                      entries.end());
        entries << t + QLatin1Char('=') + spec;
        fill(entries);
    });
    connect(del, &QPushButton::clicked, &dlg, [&entries, list, fill] {
        if (QListWidgetItem *it = list->currentItem()) {
            entries.removeAll(it->data(Qt::UserRole).toString());
            fill(entries);
        }
    });
    auto *bb = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    connect(bb, &QDialogButtonBox::accepted, &dlg, &QDialog::accept);
    connect(bb, &QDialogButtonBox::rejected, &dlg, &QDialog::reject);
    lay->addWidget(bb);
    dlg.resize(460, 360);
    if (dlg.exec() == QDialog::Accepted) {
        entries.sort();
        send(QStringLiteral("time_backgrounds"), entries);
        flush();
    }
}

void TunerWindow::setDefaults()
{
    const QJsonObject d = m_client->state().value(QStringLiteral("defaults")).toObject();
    QVariantMap values;
    for (const SliderRow &r : std::as_const(m_detRows)) {     // (only these: not the effects)
        if (r.key == QStringLiteral("image_blur") || r.key == QStringLiteral("blur") || !d.contains(r.key)) {
            continue;
        }
        values.insert(r.key, d.value(r.key).toVariant());
    }
    values.insert(QStringLiteral("adaptive_thresholds"), d.value(QStringLiteral("adaptive_thresholds")).toBool());
    m_client->set(values);
}

void TunerWindow::writeConfig()
{
    flush();
    QTimer::singleShot(400, this, [this] { m_client->save(true); });   // after the last change is applied
}

void TunerWindow::requestPreview()
{
    if (isVisible() && m_client->connected()) {
        m_client->requestPreview(kPreviewW, m_previewView->currentData().toString());
    }
}

void TunerWindow::watch()
{
    // 3 s: the camera stays on while this keeps coming, and goes off with the usual idle delay after
    if (m_holdAllowed && isVisible() && m_holdCamera->isChecked() && m_client->connected()) {
        m_client->watch(3.0);
    }
}

bool TunerWindow::canDragPresenter() const
{
    const QString mode = m_client->settings().value(QStringLiteral("presenter")).toString();
    return (mode == QStringLiteral("small") || mode == QStringLiteral("large"))
        && m_client->status().value(QStringLiteral("presenter_state")).toString() == QStringLiteral("running")
        && m_previewView->currentData().toString() == QStringLiteral("composite") && !m_previewImg.isNull();
}

QString TunerWindow::dropPosition(const QPoint &p) const
{
    // the image is centred in the label
    const QRect r((kPreviewW - m_previewImg.width()) / 2, (kPreviewH - m_previewImg.height()) / 2, m_previewImg.width(), m_previewImg.height());
    const double fx = std::clamp((p.x() - r.left()) / double(std::max(1, r.width())), 0.0, 1.0);
    const double fy = std::clamp((p.y() - r.top()) / double(std::max(1, r.height())), 0.0, 1.0);
    if (m_client->settings().value(QStringLiteral("presenter")).toString() == QStringLiteral("large")) {
        return fx < 1.0 / 3 ? QStringLiteral("bottom-left") : fx > 2.0 / 3 ? QStringLiteral("bottom-right") : QStringLiteral("bottom-center");
    }
    return QStringLiteral("%1-%2").arg(fy < 0.5 ? QStringLiteral("top") : QStringLiteral("bottom"),
                                       fx < 0.5 ? QStringLiteral("left") : QStringLiteral("right"));
}

void TunerWindow::showPreviewImage()
{
    if (!m_dragging) {
        m_preview->setPixmap(QPixmap::fromImage(m_previewImg));
        return;
    }
    // while dragging: where it will go (outline) and the bubble under the cursor
    QImage img = m_previewImg.copy();
    QPainter p(&img);
    p.setRenderHint(QPainter::Antialiasing);
    const QPoint off((kPreviewW - img.width()) / 2, (kPreviewH - img.height()) / 2);
    const QString pos = dropPosition(m_dragPos);
    const bool large = m_client->settings().value(QStringLiteral("presenter")).toString() == QStringLiteral("large");
    const QSizeF sz = large ? QSizeF(img.width() * 0.3, img.height() * m_client->settings().value(QStringLiteral("presenter_size")).toDouble())
                            : QSizeF(1, 1) * img.height() * m_client->settings().value(QStringLiteral("bubble_size")).toDouble();
    const double m = img.height() * 28.0 / 720;
    QRectF target(QPointF(pos.endsWith(QStringLiteral("right")) ? img.width() - sz.width() - m
                          : pos.endsWith(QStringLiteral("center")) ? (img.width() - sz.width()) / 2 : m,
                          pos.startsWith(QStringLiteral("top")) ? m : img.height() - sz.height() - (large ? 0 : m)),
                  sz);
    p.setPen(QPen(QColor(255, 255, 255, 230), 2, Qt::DashLine));
    p.setBrush(QColor(255, 255, 255, 50));
    if (large) {
        p.drawRoundedRect(target, 8, 8);
    } else {
        p.drawEllipse(target);
    }
    p.setPen(QPen(QColor(255, 255, 255, 200), 2));
    p.setBrush(QColor(61, 174, 233, 90));
    const QPointF c = m_dragPos - off;
    if (large) {
        p.drawRoundedRect(QRectF(c - QPointF(sz.width() / 2, sz.height() / 2), sz), 8, 8);
    } else {
        p.drawEllipse(c, sz.width() / 2, sz.height() / 2);
    }
    p.end();
    m_preview->setPixmap(QPixmap::fromImage(img));
}

bool TunerWindow::eventFilter(QObject *obj, QEvent *e)
{
    if (obj != m_preview) {
        return QWidget::eventFilter(obj, e);
    }
    switch (e->type()) {
    case QEvent::MouseButtonPress:
        if (canDragPresenter() && static_cast<QMouseEvent *>(e)->button() == Qt::LeftButton) {
            m_dragging = true;
            m_dragPos = static_cast<QMouseEvent *>(e)->position().toPoint();
            m_preview->setCursor(Qt::ClosedHandCursor);
            showPreviewImage();
            return true;
        }
        break;
    case QEvent::MouseMove:
        if (m_dragging) {
            m_dragPos = static_cast<QMouseEvent *>(e)->position().toPoint();
            showPreviewImage();
            return true;
        }
        m_preview->setCursor(canDragPresenter() ? Qt::OpenHandCursor : Qt::ArrowCursor);
        m_preview->setToolTip(canDragPresenter() ? QStringLiteral("Drag to move the presenter overlay") : QString());
        break;
    case QEvent::MouseButtonRelease:
        if (m_dragging) {
            m_dragging = false;
            m_preview->setCursor(Qt::OpenHandCursor);
            send(QStringLiteral("presenter_position"), dropPosition(static_cast<QMouseEvent *>(e)->position().toPoint()));
            flush();
            showPreviewImage();
            return true;
        }
        break;
    default:
        break;
    }
    return QWidget::eventFilter(obj, e);
}

void TunerWindow::showEvent(QShowEvent *e)
{
    QWidget::showEvent(e);
    m_watchTimer->start();
    watch();
    m_client->setPollInterval(1000);
    m_client->refresh();
    m_previewTimer->start();
    Q_EMIT visibilityChanged(true);
}

void TunerWindow::hideEvent(QHideEvent *e)
{
    QWidget::hideEvent(e);
    flush();
    m_watchTimer->stop();
    m_client->setPollInterval(5000);
    m_previewTimer->stop();
    Q_EMIT visibilityChanged(false);
}
