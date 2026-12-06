#include "startup_dialog.h"

#include <memory>

#include <gtk/gtk.h>

namespace {

struct DialogState {
  GtkWidget* entry_cmp = nullptr;
  GtkWidget* entry_cal = nullptr;
  GtkWidget* entry_project = nullptr;
  GtkWidget* combo_boards = nullptr;
  GtkWidget* entry_width = nullptr;
  StartupInputs result;
  bool submitted = false;
};

void submit(DialogState* state) {
  state->result.cmp = gtk_entry_get_text(GTK_ENTRY(state->entry_cmp));
  state->result.cal = gtk_entry_get_text(GTK_ENTRY(state->entry_cal));
  state->result.project = gtk_entry_get_text(GTK_ENTRY(state->entry_project));
  gchar* boards = gtk_combo_box_text_get_active_text(GTK_COMBO_BOX_TEXT(state->combo_boards));
  state->result.boards = boards ? boards : "";
  g_free(boards);
  state->result.road_width = gtk_entry_get_text(GTK_ENTRY(state->entry_width));
  state->submitted = true;
  gtk_main_quit();
}

void on_submit_clicked(GtkWidget*, gpointer data) { submit(static_cast<DialogState*>(data)); }

void on_entry_activate(GtkWidget*, gpointer data) { submit(static_cast<DialogState*>(data)); }

gboolean on_delete(GtkWidget*, GdkEvent*, gpointer) {
  gtk_main_quit();
  return FALSE;
}

GtkWidget* add_row(GtkWidget* grid, int row, const char* label_text, const std::string& default_value) {
  GtkWidget* label = gtk_label_new(label_text);
  gtk_widget_set_halign(label, GTK_ALIGN_START);
  gtk_grid_attach(GTK_GRID(grid), label, 0, row, 1, 1);

  GtkWidget* entry = gtk_entry_new();
  gtk_entry_set_text(GTK_ENTRY(entry), default_value.c_str());
  gtk_entry_set_width_chars(GTK_ENTRY(entry), 70);
  gtk_grid_attach(GTK_GRID(grid), entry, 0, row + 1, 1, 1);
  return entry;
}

}  // namespace

std::optional<StartupInputs> show_startup_dialog(const Config& cfg) {
  int argc = 0;
  gtk_init(&argc, nullptr);

  GtkWidget* window = gtk_window_new(GTK_WINDOW_TOPLEVEL);
  gtk_window_set_title(GTK_WINDOW(window), "Input video file paths");
  gtk_window_set_position(GTK_WINDOW(window), GTK_WIN_POS_CENTER);
  gtk_container_set_border_width(GTK_CONTAINER(window), 12);

  GtkWidget* grid = gtk_grid_new();
  gtk_grid_set_row_spacing(GTK_GRID(grid), 6);
  gtk_container_add(GTK_CONTAINER(window), grid);

  auto state = std::make_unique<DialogState>();

  state->entry_cmp = add_row(grid, 0, "Comparison Video Path:", cfg.comparison_video_path);
  state->entry_cal = add_row(grid, 2, "Calibration Video Path:", cfg.cali_video_path);
  state->entry_project = add_row(grid, 4, "Project folder:", cfg.project_folder);

  GtkWidget* boards_label = gtk_label_new("Number of checkerboards (2 side by side, 4 as 2x2):");
  gtk_widget_set_halign(boards_label, GTK_ALIGN_START);
  gtk_grid_attach(GTK_GRID(grid), boards_label, 0, 6, 1, 1);
  state->combo_boards = gtk_combo_box_text_new();
  gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(state->combo_boards), "2");
  gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(state->combo_boards), "4");
  gtk_combo_box_set_active(GTK_COMBO_BOX(state->combo_boards), cfg.num_boards == 4 ? 1 : 0);
  gtk_widget_set_halign(state->combo_boards, GTK_ALIGN_START);
  gtk_grid_attach(GTK_GRID(grid), state->combo_boards, 0, 7, 1, 1);

  state->entry_width = add_row(grid, 8, "Input Road Width in pixels.",
                                std::to_string(static_cast<long long>(cfg.road_width_px)));

  GtkWidget* submit_btn = gtk_button_new_with_label("Submit");
  gtk_grid_attach(GTK_GRID(grid), submit_btn, 0, 10, 1, 1);

  g_signal_connect(submit_btn, "clicked", G_CALLBACK(on_submit_clicked), state.get());
  g_signal_connect(state->entry_cmp, "activate", G_CALLBACK(on_entry_activate), state.get());
  g_signal_connect(state->entry_cal, "activate", G_CALLBACK(on_entry_activate), state.get());
  g_signal_connect(state->entry_project, "activate", G_CALLBACK(on_entry_activate), state.get());
  g_signal_connect(state->entry_width, "activate", G_CALLBACK(on_entry_activate), state.get());
  g_signal_connect(window, "delete-event", G_CALLBACK(on_delete), nullptr);

  gtk_widget_show_all(window);
  gtk_main();
  gtk_widget_destroy(window);
  while (gtk_events_pending()) gtk_main_iteration();

  if (!state->submitted) return std::nullopt;
  return state->result;
}
