#include "ui/dialogs.h"

#include "core/classes.h"
#include "core/pyfmt.h"
#include "core/session.h"
#include "sam/sam_engine.h"

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDialogButtonBox>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFormLayout>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QProgressDialog>
#include <QPushButton>
#include <QSettings>
#include <QTableWidget>
#include <QTextBrowser>
#include <QVBoxLayout>

#include <algorithm>

namespace dr {

namespace {

const QStringList kSummaryHeaders = {"Class",       "TP",    "FP",      "FN",       "Precision %",
                                     "Recall %",    "F1 %",  "Added",   "Deleted",  "Modified",
                                     "Reclassified", "AI qty", "Reviewed qty", "Qty diff %"};

const char* kShortcutsHtml = R"(
<h3>Navigation &amp; review</h3>
<table cellpadding=3>
<tr><td><b>→ / PgDown</b></td><td>Next frame</td></tr>
<tr><td><b>← / PgUp</b></td><td>Previous frame</td></tr>
<tr><td><b>R</b> or <b>Ctrl+Enter</b></td><td>Mark reviewed &amp; go to next</td></tr>
<tr><td><b>U</b></td><td>Mark unreviewed</td></tr>
<tr><td><b>F</b></td><td>Flag / unflag with comment</td></tr>
<tr><td><b>Ctrl+G</b></td><td>Go to frame number</td></tr>
<tr><td><b>Ctrl+S</b></td><td>Save (edits also auto-save when you change frame)</td></tr>
<tr><td><b>Ctrl+Shift+U</b></td><td>Switch user (the name saved with your edits)</td></tr>
</table>
<h3>Display modes</h3>
<table cellpadding=3>
<tr><td><b>F1</b></td><td>AI only (read-only)</td></tr>
<tr><td><b>F2</b></td><td>AI vs Human side by side: AI result on the left (read-only; red × = deleted by reviewer), reviewed version on the right (editable; green = added, orange = edited). Zoom, pan and a mouse crosshair are mirrored between the two.</td></tr>
<tr><td><b>F3</b></td><td>Human only (reviewed polygons)</td></tr>
<tr><td><b>L</b></td><td>Show / hide class labels</td></tr>
<tr><td><b>H</b></td><td>Hide / show all distresses (toolbar button <i>Hide Distresses</i>)</td></tr>
<tr><td><b>Shift+H</b></td><td>Hide the selected distresses on this frame, to reach the ones under them (view only)</td></tr>
<tr><td><b>Ctrl+Shift+H</b></td><td>Show the distresses hidden with Shift+H (or click 👁 in the distress list)</td></tr>
</table>
<h3>Tools</h3>
<table cellpadding=3>
<tr><td><b>S</b></td><td>Select (click; drag a box to select several; Ctrl+click adds or removes one)</td></tr>
<tr><td></td><td>Toolbar <i>Merge</i>: joins the selected polygons that have the same class and overlap into one; the rest of the selection is left as it is</td></tr>
<tr><td><b>A</b></td><td>Add polygon: click points; <b>C</b> / double-click / Enter / right-click to close it;
 Backspace removes the last point; Esc cancels</td></tr>
<tr><td><b>E</b></td><td>Edit: drag vertices or the whole polygon; Shift+click an edge inserts a vertex;
 Alt+click or right-click a vertex removes it</td></tr>
<tr><td></td><td><i>Vertices always stay on the image: clicks outside snap to the edge, drags stop at the border.</i></td></tr>
<tr><td><b>M</b></td><td>SAM (Segment Anything): left-click the distress (+), right-click background (−); <b>Tab</b> cycles candidate masks; <b>[</b> / <b>]</b> rougher / finer outline (toolbar <i>SAM detail</i>); <b>C</b> / Enter accepts; Backspace removes last point; Esc clears. Runs on the GPU when available, otherwise on the CPU.</td></tr>
<tr><td><b>Del</b> (Mac: <b>delete ⌫</b>)</td><td>Delete selected polygon(s)</td></tr>
<tr><td><b>X</b></td><td>Polygon Delete: click points around the area to clear; <b>C</b> / double-click / Enter / right-click closes it.
 Every visible distress except weathering loses the part inside it (cracks cut in two become separate pieces); Esc cancels, Ctrl+Z undoes</td></tr>
<tr><td><b>D</b></td><td>Distance: click two points to see the distance, e.g. <i>4.30 ft = 4 ft 3.600 in</i> (100 px = 1 ft);
 a third click starts a new one; right-click / Esc clears. Read-only, works in every view</td></tr>
<tr><td><b>C</b></td><td>Change class of selected polygon(s) (while drawing: close the polygon)</td></tr>
<tr><td><b>0–9</b></td><td>Pick class id 0–9 for new polygons (use the toolbar class list for 10–26)</td></tr>
<tr><td><b>Ctrl+Z / Ctrl+Y</b></td><td>Undo / redo (per frame)</td></tr>
</table>
<h3>Copy &amp; paste</h3>
<table cellpadding=3>
<tr><td><b>Ctrl+C / Ctrl+X</b></td><td>Copy / cut selected polygons</td></tr>
<tr><td><b>Ctrl+V</b></td><td>Paste at the same position (works on another frame)</td></tr>
<tr><td><b>Ctrl+Shift+V</b></td><td>Paste centered at the mouse cursor</td></tr>
<tr><td><b>Ctrl+D</b></td><td>Duplicate in this frame</td></tr>
<tr><td>Edit menu</td><td>Paste to next N frames</td></tr>
</table>
<h3>QA</h3>
<table cellpadding=3>
<tr><td><b>F9</b></td><td>QA summary (precision / recall / edits / quantities)</td></tr>
<tr><td><b>F11</b></td><td>This help</td></tr>
</table>
<h3>Zoom &amp; pan</h3>
<table cellpadding=3>
<tr><td><b>Mouse wheel</b></td><td>Zoom around the cursor (Shift+wheel scrolls sideways)</td></tr>
<tr><td><b>+ / −</b></td><td>Zoom in / out</td></tr>
<tr><td><b>Ctrl+0</b></td><td>Fit to window</td></tr>
<tr><td><b>Ctrl+1</b></td><td>Actual size (100%)</td></tr>
<tr><td><b>W</b></td><td>Fit width (for tall stitched images)</td></tr>
<tr><td><b>Middle-drag</b> or <b>Space+drag</b></td><td>Pan</td></tr>
<tr><td><b>Trackpad</b></td><td>Two-finger scroll pans; pinch or Ctrl+scroll zooms</td></tr>
<tr><td></td><td><i>On a Mac, Ctrl in this list is ⌘, and F-keys need fn unless they are set as standard function keys.</i></td></tr>
</table>
<h3>Window</h3>
<table cellpadding=3>
<tr><td><b>Ctrl+M / F10 / Ctrl+Shift+0 / F12</b></td><td>Minimize / maximize-restore / normal size / full screen (Mac: also ⌃⌘F)</td></tr>
</table>
)";

}  // namespace

// ---- QA -------------------------------------------------------------------------------------------

QaDialog::QaDialog(Session* session, const Flags& flags, double iou_thr, QWidget* parent)
    : QDialog(parent), session_(session), flags_(flags) {
  setWindowTitle(QStringLiteral("QA Summary"));
  resize(1100, 600);
  iou_ = new QDoubleSpinBox;
  iou_->setRange(0.05, 0.95);
  iou_->setSingleStep(0.05);
  iou_->setValue(iou_thr);
  auto* recompute = new QPushButton(QStringLiteral("Recompute"));
  connect(recompute, &QPushButton::clicked, this, &QaDialog::compute);
  auto* top = new QHBoxLayout;
  top->addWidget(new QLabel(QStringLiteral("IoU match threshold:")));
  top->addWidget(iou_);
  top->addWidget(recompute);
  top->addStretch(1);

  header_ = new QLabel;
  header_->setWordWrap(true);
  table_ = new QTableWidget(0, static_cast<int>(kSummaryHeaders.size()));
  table_->setHorizontalHeaderLabels(kSummaryHeaders);
  table_->verticalHeader()->setVisible(false);
  table_->setEditTriggers(QAbstractItemView::NoEditTriggers);
  table_->horizontalHeader()->setSectionResizeMode(QHeaderView::ResizeToContents);
  auto* note = new QLabel(QStringLiteral(
      "AI polygons are treated as predictions and reviewed polygons as ground truth. TP = matched within the same "
      "class (IoU ≥ threshold); FP = AI polygon the reviewer removed or moved away; FN = distress the AI missed. "
      "Added/Deleted/Modified/Reclassified count reviewer edits. Quantities: ft², or ft for cracks. Only reviewed "
      "frames are included."));
  note->setWordWrap(true);
  note->setStyleSheet(QStringLiteral("color: gray;"));

  auto* buttons = new QDialogButtonBox(QDialogButtonBox::Close);
  QPushButton* exp = buttons->addButton(QStringLiteral("Export CSV…"), QDialogButtonBox::ActionRole);
  connect(exp, &QPushButton::clicked, this, &QaDialog::export_csv);
  connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);

  auto* lay = new QVBoxLayout(this);
  lay->addLayout(top);
  lay->addWidget(header_);
  lay->addWidget(table_, 1);
  lay->addWidget(note);
  lay->addWidget(buttons);
  compute();
}

void QaDialog::compute() {
  int n = 0;
  for (const Frame* f : session_->frames) n += f->is_reviewed() ? 1 : 0;
  QProgressDialog dlg(QStringLiteral("Computing QA…"), QStringLiteral("Cancel"), 0, std::max(n, 1), this);
  dlg.setWindowModality(Qt::WindowModal);
  dlg.setMinimumDuration(300);
  try {
    report_ = compute_qa(*session_, flags_, iou_->value(), [&](int i, int) {
      dlg.setValue(i);
      QApplication::processEvents();
      return dlg.wasCanceled();
    });
  } catch (const std::exception& e) {
    dlg.close();
    QMessageBox::critical(this, QStringLiteral("QA failed"), QString::fromUtf8(e.what()));
    return;
  }
  dlg.close();
  const QaReport& r = report_;
  int tp = 0, fp = 0, fn = 0;
  for (const auto& [cls, cs] : r.per_class) {
    tp += cs.tp;
    fp += cs.fp;
    fn += cs.fn;
  }
  const double p = tp + fp ? static_cast<double>(tp) / (tp + fp) * 100 : 0;
  const double rc = tp + fn ? static_cast<double>(tp) / (tp + fn) * 100 : 0;
  QStringList rv;
  for (auto it = r.reviewers.begin(); it != r.reviewers.end(); ++it) rv << QStringLiteral("%1: %2").arg(it.key()).arg(it.value());
  const QString reviewers = rv.isEmpty() ? QStringLiteral("—") : rv.join(QStringLiteral(", "));
  header_->setText(QStringLiteral("<b>Progress:</b> %1 / %2 frames reviewed (%3%), %4 flagged. "
                                  "<b>Overall AI:</b> precision %5%, recall %6% "
                                  "(TP %7, FP %8, FN %9, reclassified %10). <b>Reviewers:</b> %11")
                       .arg(r.reviewed)
                       .arg(r.total)
                       .arg(fixed(static_cast<double>(r.reviewed) / std::max(r.total, 1) * 100, 0))
                       .arg(r.flagged)
                       .arg(fixed(p, 1), fixed(rc, 1))
                       .arg(tp)
                       .arg(fp)
                       .arg(fn)
                       .arg(r.reclassified)
                       .arg(reviewers.toHtmlEscaped()));
  const auto rows = summary_rows(r);
  table_->setRowCount(static_cast<int>(rows.size()));
  for (int i = 0; i < static_cast<int>(rows.size()); ++i) {
    for (int j = 0; j < static_cast<int>(rows[i].size()); ++j) {
      const QVariant& v = rows[i][j];
      auto* item = new QTableWidgetItem(cell_text(v));
      if (j) item->setTextAlignment(Qt::AlignRight | Qt::AlignVCenter);
      if ((j == 4 || j == 5 || j == 6) && v.typeId() == QMetaType::Double) {
        // red below 50%, amber below 80%
        const double x = v.toDouble();
        if (x < 50) {
          item->setForeground(QBrush(QColor(220, 50, 50)));
        } else if (x < 80) {
          item->setForeground(QBrush(QColor(230, 140, 0)));
        }
      }
      table_->setItem(i, j, item);
    }
  }
}

void QaDialog::export_csv() {
  const QString out = QFileDialog::getExistingDirectory(this, QStringLiteral("Export QA report to folder"), session_->root);
  if (out.isEmpty()) return;
  try {
    const QStringList paths = export_qa(report_, out);
    QMessageBox::information(this, QStringLiteral("QA export"), QStringLiteral("Wrote:\n") + paths.join(u'\n'));
  } catch (const std::exception& e) {
    QMessageBox::critical(this, QStringLiteral("QA export failed"), QString::fromUtf8(e.what()));
  }
}

// ---- settings ---------------------------------------------------------------------------------------

SettingsDialog::SettingsDialog(const QString& reviewer, const Flags& flags, const QString& label_space, double iou_thr,
                               const SamSettings& sam, const QString& sam_device_info, QWidget* parent)
    : QDialog(parent) {
  setWindowTitle(QStringLiteral("Settings"));
  reviewer_ = new QLineEdit(reviewer);
  ravel_ = new QCheckBox(QStringLiteral("run_ravel_weather (Ravel/Weather classes, Weather-L)"));
  ravel_->setChecked(flags.run_ravel_weather);
  pothole_ = new QCheckBox(QStringLiteral("run_pothole (Pothole area and L/M/H counts)"));
  pothole_->setChecked(flags.run_pothole);
  lt_block_ = new QCheckBox(QStringLiteral("convert_LT_to_Block"));
  lt_block_->setChecked(flags.convert_LT_to_Block);
  space_ = new QComboBox;
  space_->addItem(QStringLiteral("Image width on both axes (predict_v5_merge.py output)"), kLabelSpaceWidth);
  space_->addItem(QStringLiteral("Image width / height (standard YOLO datasets)"), kLabelSpaceImage);
  space_->setCurrentIndex(std::max(0, space_->findData(label_space)));
  iou_ = new QDoubleSpinBox;
  iou_->setRange(0.05, 0.95);
  iou_->setSingleStep(0.05);
  iou_->setValue(iou_thr);

  auto* form = new QFormLayout;
  form->addRow(QStringLiteral("Reviewer name:"), reviewer_);
  form->addRow(new QLabel(QStringLiteral("<b>Quantity rules</b> (same flags as predict_v5_merge.py)")));
  form->addRow(ravel_);
  form->addRow(pothole_);
  form->addRow(lt_block_);
  form->addRow(QStringLiteral("Label coordinates normalized by:"), space_);
  auto* hint = new QLabel(QStringLiteral("Only matters for non-square images such as the stitched \"combine\" frames. "
                                         "Square frames look the same either way."));
  hint->setWordWrap(true);
  hint->setStyleSheet(QStringLiteral("color: gray;"));
  form->addRow(hint);
  form->addRow(QStringLiteral("QA IoU match threshold:"), iou_);

  // Segment Anything
  sam_model_ = new QComboBox;
  sam_model_->addItem(QStringLiteral("Auto (SAM 2.1 base+ if installed, else tiny)"), kSamModelAuto);
  sam_model_->addItem(QStringLiteral("SAM 2.1 base+ (best quality)"), kSamModelBase);
  sam_model_->addItem(QStringLiteral("SAM 2.1 tiny (faster on CPU)"), kSamModelTiny);
  sam_model_->setCurrentIndex(std::max(0, sam_model_->findData(sam.model)));
  sam_dir_ = new QLineEdit(sam.models_dir);
  sam_dir_->setPlaceholderText(QStringLiteral("default: 'models' next to the app"));
  auto* browse = new QPushButton(QStringLiteral("Browse…"));
  connect(browse, &QPushButton::clicked, this, [this] {
    const QString d = QFileDialog::getExistingDirectory(this, QStringLiteral("Folder with the SAM .onnx files"),
                                                        sam_dir_->text());
    if (!d.isEmpty()) sam_dir_->setText(d);
  });
  auto* dir_row = new QHBoxLayout;
  dir_row->addWidget(sam_dir_, 1);
  dir_row->addWidget(browse);
  sam_device_ = new QComboBox;
  sam_device_->addItem(QStringLiteral("Auto (GPU if available, else CPU)"), kSamDeviceAuto);
#ifdef _WIN32
  sam_device_->addItem(QStringLiteral("GPU (DirectML), CPU if it fails"), kSamDeviceGpu);
#elif defined(__APPLE__)
  // No GPU entry: CoreML is slower than the CPU for SAM 2.1 (see SamEngine::load)
#else
  sam_device_->addItem(QStringLiteral("GPU (CUDA), CPU if it fails"), kSamDeviceGpu);
#endif
  sam_device_->addItem(QStringLiteral("CPU only"), kSamDeviceCpu);
  sam_device_->setCurrentIndex(std::max(0, sam_device_->findData(sam.device)));
  form->addRow(new QLabel(QStringLiteral("<b>Segment Anything (SAM tool, key M)</b>")));
  auto [ok, reason] = sam_available(sam.models_dir);
  if (!ok) {
    auto* warn = new QLabel(reason);
    warn->setWordWrap(true);
    warn->setStyleSheet(QStringLiteral("color: #c06000;"));
    form->addRow(warn);
  }
  form->addRow(QStringLiteral("Model:"), sam_model_);
  form->addRow(QStringLiteral("Model folder:"), dir_row);
  form->addRow(QStringLiteral("Device:"), sam_device_);
  if (!sam_device_info.isEmpty()) {
    auto* info = new QLabel(QStringLiteral("In use: ") + sam_device_info);
    info->setWordWrap(true);
    info->setStyleSheet(QStringLiteral("color: gray;"));
    form->addRow(QString(), info);
  }
  auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
  connect(buttons, &QDialogButtonBox::accepted, this, &QDialog::accept);
  connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
  auto* lay = new QVBoxLayout(this);
  lay->addLayout(form);
  lay->addWidget(buttons);
}

QString SettingsDialog::reviewer() const { return reviewer_->text().trimmed(); }

Flags SettingsDialog::flags() const {
  Flags f;
  f.run_ravel_weather = ravel_->isChecked();
  f.run_pothole = pothole_->isChecked();
  f.convert_LT_to_Block = lt_block_->isChecked();
  return f;
}

QString SettingsDialog::label_space() const { return space_->currentData().toString(); }

double SettingsDialog::iou_thr() const { return iou_->value(); }

SamSettings SettingsDialog::sam_settings() const {
  return {sam_model_->currentData().toString(), sam_dir_->text().trimmed(), sam_device_->currentData().toString()};
}

// ---- sign in ----------------------------------------------------------------------------------------

namespace {
const QString kRecentKey = QStringLiteral("recent_reviewers");
constexpr int kMaxRecent = 8;
}  // namespace

QStringList recent_reviewers(const QSettings& settings) {
  const QVariant v = settings.value(kRecentKey);
  const QStringList raw = v.typeId() == QMetaType::QStringList ? v.toStringList() : v.toString().split(u'\n');
  QStringList out;
  for (const QString& n : raw) {
    if (!n.trimmed().isEmpty()) out << n.trimmed();
  }
  return out;
}

void remember_reviewer(QSettings& settings, const QString& name) {
  QStringList names{name};
  for (const QString& n : recent_reviewers(settings)) {
    if (n != name) names << n;
  }
  settings.setValue(kRecentKey, names.mid(0, kMaxRecent).join(u'\n'));
  settings.setValue("reviewer", name);
}

SignInDialog::SignInDialog(const QStringList& recent, const QString& current, bool startup, QWidget* parent)
    : QDialog(parent) {
  setWindowTitle(startup ? QStringLiteral("ASTM Distress Review – sign in") : QStringLiteral("Switch user"));
  auto* text = new QLabel(QStringLiteral("<b>Who is reviewing?</b><br>Your name is saved with every polygon you add "
                                         "or change and with every frame you mark reviewed."));
  text->setWordWrap(true);
  name_ = new QComboBox;
  name_->setEditable(true);
  name_->setInsertPolicy(QComboBox::NoInsert);
  name_->addItems(recent);
  name_->setCurrentText(!current.isEmpty() ? current : (recent.isEmpty() ? QString() : recent.first()));
  name_->lineEdit()->setPlaceholderText(QStringLiteral("Your name or initials"));
  name_->lineEdit()->selectAll();
  auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
  buttons->button(QDialogButtonBox::Ok)->setText(startup ? QStringLiteral("Start reviewing") : QStringLiteral("Switch"));
  if (startup) buttons->button(QDialogButtonBox::Cancel)->setText(QStringLiteral("Quit"));
  connect(buttons, &QDialogButtonBox::accepted, this, [this] {
    if (!value().isEmpty()) {
      accept();
    } else {
      name_->setFocus();
    }
  });
  connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
  auto* lay = new QVBoxLayout(this);
  lay->addWidget(text);
  lay->addWidget(name_);
  lay->addWidget(buttons);
  resize(380, sizeHint().height());
}

QString SignInDialog::value() const { return name_->currentText().trimmed(); }

// ---- flag -------------------------------------------------------------------------------------------

FlagDialog::FlagDialog(const QString& comment, QWidget* parent) : QDialog(parent) {
  setWindowTitle(QStringLiteral("Flag frame for second opinion"));
  flagged_ = new QCheckBox(QStringLiteral("Flagged"));
  // Checked by default: pressing F means "flag this"; uncheck to clear an existing flag
  flagged_->setChecked(true);
  comment_ = new QLineEdit(comment);
  comment_->setPlaceholderText(QStringLiteral("Why? e.g. \"unsure if L-T-M or L-T-H\""));
  auto* form = new QFormLayout;
  form->addRow(flagged_);
  form->addRow(QStringLiteral("Comment:"), comment_);
  auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
  connect(buttons, &QDialogButtonBox::accepted, this, &QDialog::accept);
  connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
  auto* lay = new QVBoxLayout(this);
  lay->addLayout(form);
  lay->addWidget(buttons);
}

bool FlagDialog::flagged() const { return flagged_->isChecked(); }
QString FlagDialog::comment() const { return comment_->text().trimmed(); }

// ---- shortcuts ----------------------------------------------------------------------------------------

ShortcutsDialog::ShortcutsDialog(QWidget* parent) : QDialog(parent) {
  setWindowTitle(QStringLiteral("Keyboard shortcuts"));
  resize(620, 700);
  auto* text = new QTextBrowser;
  text->setHtml(QString::fromUtf8(kShortcutsHtml));
  auto* buttons = new QDialogButtonBox(QDialogButtonBox::Close);
  connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
  auto* lay = new QVBoxLayout(this);
  lay->addWidget(text);
  lay->addWidget(buttons);
}

// ---- DistressFilterDialog ---------------------------------------------------------------------------

DistressFilterDialog::DistressFilterDialog(const QSet<int>& selected, QWidget* parent) : QDialog(parent) {
  setWindowTitle(QStringLiteral("Filter by Distress"));
  // Split "Patch-M" into type "Patch" and severity "M"; names without a severity get "—"
  const QStringList severities = {"L", "M", "H", "No"};
  QStringList types;
  QStringList cols = severities;
  struct Cell {
    int id;
    QString type, sev;
  };
  std::vector<Cell> cells;
  for (const auto& c : all_classes()) {
    const int dash = c.name.lastIndexOf(u'-');
    const QString sev = dash > 0 ? c.name.mid(dash + 1) : QString();
    const bool known = severities.contains(sev);
    const QString type = known ? c.name.left(dash) : c.name;
    if (!types.contains(type)) types << type;
    cells.push_back({c.id, type, known ? sev : QStringLiteral("—")});
    if (!cols.contains(cells.back().sev)) cols << cells.back().sev;
  }
  auto* grid = new QGridLayout;
  // Header buttons toggle a whole column / row: all on, unless all are already on
  auto toggle = [this](const QList<QCheckBox*>& group) {
    const bool all_on = std::all_of(group.begin(), group.end(), [](QCheckBox* b) { return b->isChecked(); });
    for (QCheckBox* b : group) b->setChecked(!all_on);
  };
  QMap<QString, QList<QCheckBox*>> by_type, by_sev;
  for (const Cell& c : cells) {
    auto* box = new QCheckBox;
    box->setToolTip(class_get(c.id).name);
    box->setChecked(selected.contains(c.id));
    boxes_[c.id] = box;
    by_type[c.type] << box;
    by_sev[c.sev] << box;
    grid->addWidget(box, types.indexOf(c.type) + 1, cols.indexOf(c.sev) + 1, Qt::AlignCenter);
  }
  for (int j = 0; j < cols.size(); ++j) {
    if (!by_sev.contains(cols[j])) continue;
    auto* b = new QPushButton(cols[j]);
    b->setFlat(true);
    b->setToolTip(QStringLiteral("Toggle every %1 severity").arg(cols[j]));
    connect(b, &QPushButton::clicked, this, [toggle, g = by_sev[cols[j]]] { toggle(g); });
    grid->addWidget(b, 0, j + 1);
  }
  for (int i = 0; i < types.size(); ++i) {
    auto* b = new QPushButton(types[i]);
    b->setFlat(true);
    b->setStyleSheet(QStringLiteral("text-align: left"));
    b->setToolTip(QStringLiteral("Toggle every %1 severity").arg(types[i]));
    connect(b, &QPushButton::clicked, this, [toggle, g = by_type[types[i]]] { toggle(g); });
    grid->addWidget(b, i + 1, 0);
  }
  auto* note = new QLabel(QStringLiteral(
      "Show frames whose current labels (reviewed if saved, otherwise AI) contain any checked distress."));
  note->setWordWrap(true);
  auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
  QPushButton* all = buttons->addButton(QStringLiteral("Select All"), QDialogButtonBox::ActionRole);
  QPushButton* none = buttons->addButton(QStringLiteral("Clear"), QDialogButtonBox::ActionRole);
  connect(all, &QPushButton::clicked, this, [this] {
    for (QCheckBox* b : std::as_const(boxes_)) b->setChecked(true);
  });
  connect(none, &QPushButton::clicked, this, [this] {
    for (QCheckBox* b : std::as_const(boxes_)) b->setChecked(false);
  });
  connect(buttons, &QDialogButtonBox::accepted, this, &QDialog::accept);
  connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
  auto* lay = new QVBoxLayout(this);
  lay->addWidget(note);
  lay->addLayout(grid);
  lay->addWidget(buttons);
}

QSet<int> DistressFilterDialog::selected() const {
  QSet<int> ids;
  for (auto it = boxes_.begin(); it != boxes_.end(); ++it) {
    if (it.value()->isChecked()) ids.insert(it.key());
  }
  return ids;
}

}  // namespace dr
