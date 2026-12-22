// SPDX-FileCopyrightText: 2026 The WebKam Studio authors
// SPDX-License-Identifier: GPL-3.0-or-later
// The tuning window: live preview, background, person detection, write to config.
#pragma once

#include <QDateTime>
#include <QHash>
#include <QWidget>
#include <functional>

class QCheckBox;
class QComboBox;
class QDoubleSpinBox;
class QGroupBox;
class QLabel;
class QLineEdit;
class QListWidget;
class QPushButton;
class QSlider;
class QTimer;
class WebKamClient;

struct SliderRow {
    QString key;
    QString label;
    double min, max, step;
    int decimals;
    QString help;
    bool advanced = false;
    QSlider *slider = nullptr;
    QDoubleSpinBox *spin = nullptr;
    QLabel *labelWidget = nullptr;
};

class TunerWindow : public QWidget
{
    Q_OBJECT
public:
    explicit TunerWindow(WebKamClient *client, QWidget *parent = nullptr);

    static QString modelLabel(const QString &model);
    static QString viewLabel(const QString &view);
    static QString imageLabel(const QString &spec);
    // "Other image..." / "Solid colour..." from the tray menu
    void chooseImageFile();
    void chooseColour();
    void setHoldCamera(bool allowed) { m_holdAllowed = allowed; }

Q_SIGNALS:
    void visibilityChanged(bool visible);
    void openOutputWindow();

protected:
    void showEvent(QShowEvent *e) override;
    bool eventFilter(QObject *obj, QEvent *e) override;
    void hideEvent(QHideEvent *e) override;

private:
    void buildSliders(QWidget *box, QList<SliderRow> &rows, bool advanced);
    // widgets bound to a service setting: sent on change, updated from the state
    QCheckBox *boolBox(const QString &key, const QString &text, const QString &tip = QString());
    QComboBox *choiceBox(const QString &key, const QList<QPair<QString, QString>> &items);
    QLineEdit *textBox(const QString &key, const QString &placeholder);
    QWidget *colourBox(const QString &key, const QString &title);
    QWidget *buildPresentingTab();
    QWidget *buildScenesTab();
    void updateScenes();
    QString selectedScene() const;
    void fromState();
    void updateStatus();
    void send(const QString &key, const QVariant &value);
    void flush();
    void updateGallery(const QString &current);
    void writeConfig();
    void setDefaults();
    void requestPreview();
    void watch();

    WebKamClient *m_client;
    QLabel *m_preview;
    QComboBox *m_previewView;
    QLabel *m_status;
    QLabel *m_offline;
    QPushButton *m_startService;
    QWidget *m_body;
    QWidget *m_galleryBox;
    class QGridLayout *m_galleryGrid;
    class QScrollArea *m_galleryScroll;
    QString m_galleryKey;
    QComboBox *m_model;
    QCheckBox *m_veto;
    QCheckBox *m_holdCamera;
    QTimer *m_watchTimer;
    QCheckBox *m_adaptive;
    QLabel *m_detectionNote = nullptr;
    QCheckBox *m_centerStage;
    QCheckBox *m_portrait;
    QCheckBox *m_bgPaused;
    QList<QPair<QString, std::function<void(const QJsonValue &)>>> m_binds;
    QLabel *m_presenterState = nullptr;
    QLabel *m_qualityLabel = nullptr;
    QListWidget *m_scenes = nullptr;
    QString m_scenesKey;
    QPushButton *m_recordButton = nullptr;
    QLabel *m_recordLabel = nullptr;
    QLabel *m_timeLabel = nullptr;
    QComboBox *m_sitScene = nullptr;
    QComboBox *m_standScene = nullptr;
    QLabel *m_postureLabel = nullptr;
    void editTimeBackgrounds();
    void updateRecording();
    void updatePosture();
    // drag the presenter bubble (or yourself, in large mode) in the preview
    QImage m_previewImg;
    bool m_dragging = false;
    QPoint m_dragPos;
    void showPreviewImage();
    bool canDragPresenter() const;
    QString dropPosition(const QPoint &p) const;
    QCheckBox *m_gestures;
    QLabel *m_reactionNote;
    QCheckBox *m_showAdvanced;
    QWidget *m_advancedBox;
    QLabel *m_errors;
    QList<SliderRow> m_rows;
    QList<SliderRow> m_detRows;     // the detection sliders (what "Defaults" resets)
    QString m_failure;              // the last change the service refused (shown for a while)
    QTimer *m_sendTimer;
    QTimer *m_previewTimer;
    QVariantMap m_outgoing;
    QHash<QString, qint64> m_touched;   // key -> when the user last changed it (ms)
    bool m_updating = false;
    bool m_holdAllowed = true;
};
