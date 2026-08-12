import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import csv
import numpy as np

import pandas as pd

import matplotlib.pyplot as plt

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg 

from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from pandastable import Table, config

import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import ValueWarning
from statsmodels.stats.outliers_influence import variance_inflation_factor
import warnings
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error


class RegressionAnalyzerPro:
    """Improved regression analyzer merging features from both versions.

    Design goals:
    - Robust CSV import and mapping
    - Clear UI with themes and scaling
    - Distribution tab with frequency polygon
    - Prediction dialog and prediction history
    - Defensive dataframe handling and validation
    """

    def __init__(self, root):
        self.root = root
        self.table = None
        self.graph_canvas = None
        self.notebook = None
        self.results_text = None
        self.current_mode = None
        self.model = None
        self.df = pd.DataFrame()
        self.x_cols = []
        self.y_col = 'Y'
        self.current_theme = 'light'
        self.bins = 10
        self.prediction_history = []

        self.setup_scaling()
        self.initialize_theme()
        self.setup_main_window()
        self.setup_styles()
        self.setup_menu()
        self.create_welcome_screen()

    def setup_scaling(self):
        self.base_width = 1366
        self.base_height = 768
        try:
            self.scale_factor = min(
                max(self.root.winfo_screenwidth() / self.base_width, 1.0),
                max(self.root.winfo_screenheight() / self.base_height, 1.0),
            )
        except Exception:
            self.scale_factor = 1.0

    def scale(self, size):
        return int(size * max(self.scale_factor, 1.0))

    def initialize_theme(self):
        self.themes = {
            'light': {
                'bg': '#F8F9FA', 'fg': '#212529', 'primary': "#2B69AF",
                'secondary': '#50E3C2', 'accent': '#FF6B6B',
                'table_bg': '#FFFFFF', 'grid': '#DEE2E6', 'plot_bg': '#FFFFFF'
            },
            'dark': {
                'bg': '#1A1A1A', 'fg': '#E9ECEF', 'primary': '#6C757D',
                'secondary': '#20C997', 'accent': '#FF8787',
                'table_bg': '#2D2D2D', 'grid': '#495057', 'plot_bg': '#2D2D2D'
            }
        }

    def setup_main_window(self):
        self.root.title("Advanced Regression Analyzer Pro")
        self.root.geometry(f"{self.scale(1200)}x{self.scale(700)}")
        self.root.minsize(self.scale(900), self.scale(600))
        self.root.configure(bg=self.themes[self.current_theme]['bg'])

    def setup_styles(self):
        self.style = ttk.Style()
        try:
            self.style.theme_use('clam')
        except Exception:
            pass
        self.update_styles()

    def update_styles(self):
        theme = self.themes[self.current_theme]
        self.style.configure('.', background=theme['bg'], foreground=theme['fg'],
                             font=('Segoe UI', max(9, self.scale(10))))
        self.style.configure('TFrame', background=theme['bg'])
        self.style.configure('TLabel', background=theme['bg'], foreground=theme['fg'])
        self.style.configure('Primary.TButton', background=theme['primary'], foreground='white')
        self.style.configure('Secondary.TButton', background=theme['secondary'], foreground='white')
        self.style.configure('Accent.TButton', background=theme['accent'], foreground='white')

    def setup_menu(self):
        menubar = tk.Menu(self.root)
        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Nuevo análisis", command=self.reset_analysis)
        file_menu.add_command(label="Importar CSV", command=self.import_csv)
        file_menu.add_command(label="Exportar CSV", command=self.export_csv)
        file_menu.add_separator()
        file_menu.add_command(label="Salir", command=self.root.quit)

        theme_menu = tk.Menu(menubar, tearoff=0)
        theme_menu.add_command(label="Tema Claro", command=lambda: self.toggle_theme('light'))
        theme_menu.add_command(label="Tema Oscuro", command=lambda: self.toggle_theme('dark'))

        help_menu = tk.Menu(menubar, tearoff=0)
        help_menu.add_command(label="Guía Rápida", command=self.show_quick_guide)
        help_menu.add_command(label="Ejemplo Rápido", command=self.load_quick_example)

        menubar.add_cascade(label="Archivo", menu=file_menu)
        menubar.add_cascade(label="Tema", menu=theme_menu)
        menubar.add_cascade(label="Ayuda", menu=help_menu)
        self.root.config(menu=menubar)

    def create_welcome_screen(self):
        self.clear_widgets()
        main_frame = ttk.Frame(self.root)
        main_frame.pack(expand=True, fill=tk.BOTH, padx=self.scale(20), pady=self.scale(20))

        header = ttk.Label(main_frame, text="📈 Regression Analyzer Pro", font=('Segoe UI', self.scale(20), 'bold'),
                           foreground=self.themes[self.current_theme]['primary'])
        header.pack(pady=self.scale(20))

        card_frame = ttk.Frame(main_frame)
        card_frame.pack(expand=True, fill=tk.BOTH)
        self.create_selection_card(card_frame, "📉 Regresión Simple", 'simple', 0)
        self.create_selection_card(card_frame, "📊 Regresión Múltiple", 'multi', 1)
        card_frame.columnconfigure(0, weight=1)
        card_frame.columnconfigure(1, weight=1)

    def create_selection_card(self, parent, text, mode, column):
        card = ttk.Frame(parent, relief='raised', padding=10)
        ttk.Label(card, text=text, font=('Segoe UI', self.scale(14), 'bold')).pack(pady=self.scale(8))
        ttk.Button(card, text="Seleccionar", command=lambda: self.handle_mode_selection(mode), style='Primary.TButton')
        ttk.Button(card, text="Seleccionar", command=lambda: self.handle_mode_selection(mode), style='Primary.TButton').pack(fill=tk.X, padx=self.scale(10), pady=self.scale(8))
        card.grid(row=0, column=column, padx=self.scale(10), sticky='nsew')

    def handle_mode_selection(self, mode):
        if mode == 'multi':
            self.prompt_multi_vars()
        else:
            self.setup_workspace('simple')

    def prompt_multi_vars(self):
        dialog = tk.Toplevel(self.root)
        dialog.title("Configuración de variables")
        dialog.transient(self.root)
        dialog.grab_set()
        content_frame = ttk.Frame(dialog)
        content_frame.pack(padx=20, pady=20)
        ttk.Label(content_frame, text="Número de variables independientes:").grid(row=0, column=0, pady=10)
        self.num_vars = tk.IntVar(value=2)
        spinbox = ttk.Spinbox(content_frame, from_=1, to=10, textvariable=self.num_vars, width=5)
        spinbox.grid(row=0, column=1, pady=10, padx=10)
        btn_frame = ttk.Frame(content_frame)
        btn_frame.grid(row=1, columnspan=2, pady=10)
        ttk.Button(btn_frame, text="Cancelar", command=dialog.destroy).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Aceptar", command=lambda: self.handle_multi_config(dialog)).pack(side=tk.LEFT, padx=5)

    def handle_multi_config(self, dialog):
        try:
            num_vars = int(self.num_vars.get())
            if num_vars < 1:
                raise ValueError("Debe tener al menos 1 variable independiente")
            self.x_cols = [f'X{i+1}' for i in range(num_vars)]
            self.initialize_dataframe()
            dialog.destroy()
            self.setup_workspace('multi')
        except Exception as e:
            messagebox.showerror("Error de configuración", str(e))

    def initialize_dataframe(self):
        cols = self.x_cols + [self.y_col]
        self.df = pd.DataFrame(columns=cols)
        # Add two empty rows to give the user something to edit
        if len(cols) > 0:
            self.df = pd.concat([self.df, pd.DataFrame([[np.nan]*len(cols), [np.nan]*len(cols)], columns=cols)], ignore_index=True)

    def setup_workspace(self, mode):
        self.current_mode = mode
        self.clear_widgets()
        if mode == 'simple':
            self.x_cols = ['X']
            self.initialize_dataframe()
        self.create_notebook()
        self.create_toolbar()

    def create_notebook(self):
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(expand=True, fill=tk.BOTH, padx=self.scale(5), pady=self.scale(5))
        self.create_data_tab()
        self.create_results_tab()
        self.create_graphs_tab()
        self.create_distribution_tab()

    def create_data_tab(self):
        data_tab = ttk.Frame(self.notebook)
        self.notebook.add(data_tab, text="📋 Datos")
        toolbar = ttk.Frame(data_tab)
        toolbar.pack(fill=tk.X, padx=self.scale(5), pady=self.scale(5))
        self.create_table_controls(toolbar)
        self.initialize_table(data_tab)

    def create_table_controls(self, parent):
        ttk.Button(parent, text="➕ Agregar Fila", command=self.add_row, style='Secondary.TButton').pack(side=tk.LEFT, padx=2)
        ttk.Button(parent, text="➖ Eliminar Fila", command=self.remove_row, style='Secondary.TButton').pack(side=tk.LEFT, padx=2)
        if self.current_mode == 'multi':
            ttk.Button(parent, text="📑 Agregar Columna", command=self.add_column, style='Secondary.TButton').pack(side=tk.LEFT, padx=2)
            ttk.Button(parent, text="🗑 Eliminar Columna", command=self.remove_column, style='Secondary.TButton').pack(side=tk.LEFT, padx=2)
        ttk.Button(parent, text="🔄 Actualizar Datos", command=self.refresh_data, style='Accent.TButton').pack(side=tk.RIGHT, padx=2)
        ttk.Button(parent, text="🔁 Limpiar NaN", command=self.dropna_prompt, style='Secondary.TButton').pack(side=tk.RIGHT, padx=2)

    def dropna_prompt(self):
        if messagebox.askyesno("Limpiar datos", "¿Desea eliminar filas con valores faltantes (NaN)?"):
            self.df = self.df.dropna().reset_index(drop=True)
            self.refresh_data()

    def initialize_table(self, parent):
        table_frame = ttk.Frame(parent)
        table_frame.pack(expand=True, fill=tk.BOTH, padx=self.scale(5), pady=self.scale(5))
        self.table = Table(table_frame, dataframe=self.df, showtoolbar=True, showstatusbar=True, editable=True)
        self.table.show()
        self.apply_table_theme()
        # paste handling for tabular clipboard content
        try:
            self.table.bind("<Control-v>", self.handle_paste)
        except Exception:
            pass

    def handle_paste(self, event=None):
        try:
            clipboard = self.root.clipboard_get()
            rows = [r for r in clipboard.splitlines() if r.strip()]
            if not rows:
                return
            parsed = [row.split('\t') for row in rows]
            start_row = 0
            start_col = 0
            for i, prow in enumerate(parsed):
                for j, val in enumerate(prow):
                    r = start_row + i
                    c = start_col + j
                    if r >= len(self.df):
                        self.df = pd.concat([self.df, pd.DataFrame([[np.nan]*len(self.df.columns)])], ignore_index=True)
                    if c < len(self.df.columns):
                        try:
                            self.df.iat[r, c] = float(val) if val.strip() else np.nan
                        except Exception:
                            self.df.iat[r, c] = val
            self.refresh_data()
        except Exception as e:
            messagebox.showerror("Error al pegar", f"No se pudo pegar los datos: {e}")

    def apply_table_theme(self):
        if self.table:
            try:
                theme = self.themes[self.current_theme]
                config.apply_options({'cellbackgr': theme['table_bg'], 'textcolor': theme['fg'], 'grid_color': theme['grid'], 'font': ('Segoe UI', self.scale(10))}, self.table)
                self.table.redraw()
            except Exception:
                pass

    def create_results_tab(self):
        results_tab = ttk.Frame(self.notebook)
        self.notebook.add(results_tab, text="📊 Resultados")
        main_frame = ttk.Frame(results_tab)
        main_frame.pack(expand=True, fill=tk.BOTH)
        stats_frame = ttk.LabelFrame(main_frame, text="Estadísticas Descriptivas", padding=10)
        stats_frame.pack(fill=tk.X, padx=5, pady=5)
        self.stats_table = ttk.Treeview(stats_frame, columns=('Variable', 'Media', 'Mediana', 'Desv', 'IQR', 'Min', 'Max'), show='headings', height=5)
        for col in self.stats_table['columns']:
            self.stats_table.heading(col, text=col)
        self.stats_table.pack(expand=True, fill=tk.BOTH)
        reg_frame = ttk.LabelFrame(main_frame, text="Resultados de Regresión", padding=10)
        reg_frame.pack(expand=True, fill=tk.BOTH, padx=5, pady=5)
        self.results_text = tk.Text(reg_frame, wrap=tk.WORD, font=('Consolas', self.scale(10)))
        scrollbar = ttk.Scrollbar(reg_frame, command=self.results_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.results_text.config(yscrollcommand=scrollbar.set)
        self.results_text.pack(expand=True, fill=tk.BOTH)

    def create_distribution_tab(self):
        dist_tab = ttk.Frame(self.notebook)
        self.notebook.add(dist_tab, text="📉 Distribución")
        main_frame = ttk.Frame(dist_tab)
        main_frame.pack(expand=True, fill=tk.BOTH, padx=10, pady=10)
        control_frame = ttk.Frame(main_frame)
        control_frame.pack(fill=tk.X, pady=5)
        ttk.Label(control_frame, text="Variable:").pack(side=tk.LEFT, padx=5)
        self.var_selector = ttk.Combobox(control_frame, state='readonly')
        self.var_selector.pack(side=tk.LEFT, padx=5)
        self.var_selector.bind('<<ComboboxSelected>>', self.update_distribution_plots)
        ttk.Label(control_frame, text="Número de bins:").pack(side=tk.LEFT, padx=5)
        # create slider without command first to avoid triggering callback before label exists
        self.bins_slider = ttk.Scale(control_frame, from_=5, to=50, orient=tk.HORIZONTAL)
        self.bins_slider.set(self.bins)
        self.bins_slider.pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)
        self.bins_label = ttk.Label(control_frame, text=f"{self.bins}")
        self.bins_label.pack(side=tk.LEFT, padx=5)
        # now configure the command so on_bins_change can safely reference bins_label
        try:
            self.bins_slider.configure(command=lambda e: self.on_bins_change())
        except Exception:
            # fallback for environments that don't support configure on ttk.Scale
            pass
        graph_frame = ttk.Frame(main_frame)
        graph_frame.pack(expand=True, fill=tk.BOTH, pady=5)
        self.dist_fig = Figure(figsize=(6, 4))
        self.dist_ax = self.dist_fig.add_subplot(111)
        self.dist_canvas = FigureCanvasTkAgg(self.dist_fig, graph_frame)
        self.dist_canvas.get_tk_widget().pack(expand=True, fill=tk.BOTH)
        table_frame = ttk.Frame(main_frame)
        table_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        self.freq_table = ttk.Treeview(table_frame, columns=('Intervalo', 'Frecuencia', 'Frec. Relativa'), show='headings', height=5)
        for col in self.freq_table['columns']:
            self.freq_table.heading(col, text=col)
        self.freq_table.pack(expand=True, fill=tk.BOTH)

    def on_bins_change(self):
        self.bins = int(float(self.bins_slider.get()))
        self.bins_label.config(text=f"{self.bins}")
        self.update_distribution_plots()

    def update_distribution_plots(self, event=None):
        if not hasattr(self, 'var_selector') or not hasattr(self, 'dist_ax'):
            return
        selected_var = self.var_selector.get()
        if not selected_var or selected_var not in self.df.columns:
            return
        data = self.df[selected_var].dropna()
        if data.empty:
            return
        self.dist_ax.clear()
        counts, bins, patches = self.dist_ax.hist(data, bins=self.bins, alpha=0.6, edgecolor='black')
        bin_centers = 0.5 * (bins[:-1] + bins[1:])
        self.dist_ax.plot(bin_centers, counts, marker='o', linestyle='-')
        self.dist_ax.set_title(f'Distribución de {selected_var}')
        self.dist_canvas.draw()
        self.update_frequency_table(data, bins, counts)

    def update_frequency_table(self, data, bins, counts):
        for item in self.freq_table.get_children():
            self.freq_table.delete(item)
        total = sum(counts) if len(counts) else 1
        for i in range(len(counts)):
            interval = f"{bins[i]:.4f} - {bins[i+1]:.4f}"
            self.freq_table.insert('', 'end', values=(interval, int(counts[i]), f"{counts[i]/total:.4f}"))

    def create_graphs_tab(self):
        graphs_tab = ttk.Frame(self.notebook)
        self.notebook.add(graphs_tab, text="📈 Gráficos")
        bottom_bar = ttk.Frame(self.root)
        bottom_bar.pack(fill=tk.X, padx=5, pady=5)
        ttk.Button(bottom_bar, text="⚙ Calcular Regresión", command=self.calculate_regression, style='Accent.TButton').pack(side=tk.RIGHT, padx=3)
        ttk.Button(bottom_bar, text="🔮 Predecir", command=self.open_prediction_dialog, style='Secondary.TButton').pack(side=tk.RIGHT, padx=3)
        ttk.Button(bottom_bar, text="💾 Exportar Resultados", command=self.export_results, style='Secondary.TButton').pack(side=tk.RIGHT, padx=3)
        ttk.Button(bottom_bar, text="📉 Calcular Estadísticas", command=self.calculate_descriptive_stats, style='Secondary.TButton').pack(side=tk.RIGHT, padx=3)

    def open_prediction_dialog(self):
        if self.model is None:
            messagebox.showwarning("Sin modelo", "Primero calcule la regresión para usar el predictor.")
            return
        dialog = tk.Toplevel(self.root)
        dialog.title("Predictor — Ingrese valores de X")
        dialog.transient(self.root)
        dialog.grab_set()
        entries = {}
        frame = ttk.Frame(dialog, padding=10)
        frame.pack(fill=tk.BOTH, expand=True)
        for i, x in enumerate(self.x_cols):
            ttk.Label(frame, text=f"{x}:").grid(row=i, column=0, sticky='w', padx=5, pady=5)
            var = tk.StringVar(value="")
            e = ttk.Entry(frame, textvariable=var)
            e.grid(row=i, column=1, padx=5, pady=5)
            entries[x] = var
        def do_predict():
            try:
                x_vals = []
                for x in self.x_cols:
                    v = entries[x].get().strip()
                    if v == "":
                        raise ValueError(f"Falta valor para {x}")
                    x_vals.append(float(v))
                X_pred = sm.add_constant(pd.DataFrame([x_vals], columns=self.x_cols))
                yhat = float(self.model.predict(X_pred)[0])
                rec = {col: float(val) for col, val in zip(self.x_cols, x_vals)}
                rec['Y_pred'] = yhat
                self.prediction_history.append(rec)
                messagebox.showinfo("Predicción", f"Predicción Y = {yhat:.4f}")
                dialog.destroy()
                self.plot_prediction_point(rec)
            except Exception as e:
                messagebox.showerror("Error en predicción", str(e))
        ttk.Button(frame, text="Predecir", command=do_predict, style='Primary.TButton').grid(row=len(self.x_cols), column=0, columnspan=2, pady=10)

    def plot_prediction_point(self, rec):
        if self.model is None:
            return
        if self.current_mode == 'simple' and len(self.x_cols) == 1:
            try:
                x_val = rec[self.x_cols[0]]
                y_val = rec['Y_pred']
                if 'is_prediction' not in self.df.columns:
                    self.df['is_prediction'] = False
                new_row = {**{c: np.nan for c in self.df.columns}, 'is_prediction': True}
                new_row[self.x_cols[0]] = x_val
                new_row[self.y_col] = y_val
                self.df = pd.concat([self.df, pd.DataFrame([new_row])], ignore_index=True, sort=False)
                self.refresh_data()
                self.update_graphs()
            except Exception:
                pass

    def create_toolbar(self):
        pass

    def calculate_descriptive_stats(self):
        try:
            self.update_dataframe()
            if self.df.empty:
                raise ValueError("DataFrame vacío")
            stats_data = []
            for col in self.df.columns:
                if self.df[col].dtype.kind in 'bifc':
                    data = self.df[col].dropna()
                    if data.empty:
                        continue
                    mean = np.mean(data)
                    median = np.median(data)
                    std = np.std(data, ddof=1) if len(data) > 1 else 0.0
                    q75, q25 = np.percentile(data, [75, 25])
                    iqr = q75 - q25
                    min_val = np.min(data)
                    max_val = np.max(data)
                    stats_data.append((col, f"{mean:.4f}", f"{median:.4f}", f"{std:.4f}", f"{iqr:.4f}", f"{min_val:.4f}", f"{max_val:.4f}"))
            for item in self.stats_table.get_children():
                self.stats_table.delete(item)
            for row in stats_data:
                self.stats_table.insert('', 'end', values=row)
            if hasattr(self, 'var_selector'):
                cols = list(self.df.columns)
                self.var_selector['values'] = cols
                if cols:
                    self.var_selector.current(0)
            messagebox.showinfo("Estadísticas", "Estadísticas descriptivas calculadas.")
        except Exception as e:
            messagebox.showerror("Error", f"No se pudieron calcular estadísticas: {e}")

    def calculate_regression(self):
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=ValueWarning)
                self.update_dataframe()
                self.validate_data()
                if len(self.df) <= len(self.x_cols) + 1:
                    raise ValueError("No hay suficientes observaciones para el número de variables seleccionadas")
                X = sm.add_constant(self.df[self.x_cols])
                y = self.df[self.y_col]
                with np.errstate(divide='ignore', invalid='ignore'):
                    self.model = sm.OLS(y, X).fit()
                if self.model is None:
                    raise ValueError("No se pudo ajustar el modelo")
                self.show_results()
                self.update_graphs()
                self.calculate_descriptive_stats()
                messagebox.showinfo("Análisis completado", "Regresión calculada exitosamente!")
        except Exception as e:
            self.model = None
            messagebox.showerror("Error en el cálculo", f"Error: {e}")

    def update_dataframe(self):
        try:
            if hasattr(self.table, 'model') and hasattr(self.table.model, 'df'):
                self.df = self.table.model.df.copy()
            numeric = self.df.apply(pd.to_numeric, errors='coerce')
            for col in numeric.columns:
                self.df[col] = numeric[col]
            self.df = self.df.dropna(how='all').reset_index(drop=True)
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo actualizar los datos: {e}")
            self.df = pd.DataFrame()

    def validate_data(self, require_y=True):
        if self.df.empty:
            raise ValueError("El dataset está vacío después de la limpieza")
        if require_y and self.y_col not in self.df.columns:
            raise ValueError(f"No se encontró la columna dependiente '{self.y_col}'")
        for col in self.x_cols + ([self.y_col] if require_y else []):
            if col not in self.df.columns:
                raise ValueError(f"Falta la columna requerida: {col}")
        if len(self.df.dropna()) < 2:
            raise ValueError("Se requieren al menos 2 filas de datos válidos")
        if (self.df[self.x_cols].var().fillna(0) == 0).any():
            raise ValueError("Al menos una variable independiente tiene varianza cero")
        if require_y and self.df[self.y_col].var() == 0:
            raise ValueError("La variable dependiente tiene varianza cero")
        corr_matrix = self.df[self.x_cols].corr().abs()
        if corr_matrix.shape[0] > 1:
            if (corr_matrix.values[np.triu_indices_from(corr_matrix, k=1)] > 0.999).any():
                raise ValueError("Existe multicolinealidad perfecta entre variables independientes")

    def show_results(self):
        if self.results_text is None:
            return
        self.results_text.delete(1.0, tk.END)
        report = []
        if self.model is None:
            report.append("No hay modelo calculado.")
            self.results_text.insert(tk.END, "\n".join(report))
            return
        report.append("=== RESULTADOS DE REGRESIÓN ===")
        report.append(f"Observaciones: {int(self.model.nobs)}")
        try:
            report.append(f"R²: {self.model.rsquared:.4f}")
            report.append(f"R² Ajustado: {self.model.rsquared_adj:.4f}")
        except:
            report.append("R²: No calculable")
        try:
            y = self.model.model.endog
            y_pred = self.model.predict()
            report.append(f"MAE: {mean_absolute_error(y, y_pred):.4f}")
            mse = mean_squared_error(y, y_pred)
            report.append(f"MSE: {mse:.4f}")
            report.append(f"RMSE: {np.sqrt(mse):.4f}")
        except:
            pass
        try:
            report.append(f"AIC: {self.model.aic:.2f}")
            report.append(f"BIC: {self.model.bic:.2f}")
        except:
            pass
        report.append("\nCOEFICIENTES:")
        params = self.model.params.to_dict()
        for k, v in params.items():
            report.append(f"{k}: {v:.6f}")
        eq = self.build_equation_string(params)
        report.append("\nECUACIÓN:")
        report.append(eq)
        if self.current_mode == 'multi':
            try:
                vif_data = {}
                for i, col in enumerate(self.x_cols):
                    vif = variance_inflation_factor(self.df[self.x_cols].values, i)
                    vif_data[col] = float(vif)
                report.append("\nVIF:")
                for c, val in vif_data.items():
                    report.append(f"{c}: {val:.4f}")
            except Exception as e:
                report.append(f"\nVIF: no calculable ({e})")
        self.results_text.insert(tk.END, "\n".join(report))

    def build_equation_string(self, params):
        terms = []
        const = params.get('const') or params.get('Intercept') or params.get('Const') or 0.0
        terms.append(f"{const:.6f}")
        for x in self.x_cols:
            coef = params.get(x, 0.0)
            terms.append(f"{coef:.6f}*{x}")
        eq = "Y = " + " + ".join(terms)
        eq = eq.replace("+ -", "- ")
        return eq

    def update_graphs(self):
        if not hasattr(self, 'notebook') or len(self.notebook.winfo_children()) < 3:
            return
        try:
            graphs_tab = self.notebook.winfo_children()[2]
            for w in graphs_tab.winfo_children():
                w.destroy()
        except Exception:
            pass
        theme = self.themes[self.current_theme]
        try:
            if self.model is None:
                fig = Figure(figsize=(6, 4))
                ax = fig.add_subplot(111)
                ax.text(0.5, 0.5, 'No hay datos para graficar', ha='center', va='center')
                ax.set_axis_off()
            elif self.current_mode == 'simple':
                fig = self.create_simple_regression_plot(theme)
            else:
                if len(self.x_cols) == 2:
                    fig = Figure(figsize=(8, 6))
                    gs = GridSpec(2, 2, figure=fig)
                    ax1 = fig.add_subplot(gs[0, 0])
                    self.create_correlation_heatmap(ax1, theme)
                    ax2 = fig.add_subplot(gs[0, 1], projection='3d')
                    self.create_3d_scatter_plot(ax2, theme)
                    ax3 = fig.add_subplot(gs[1, 0])
                    self.create_partial_regression_plot(ax3, theme, var_index=0)
                    ax4 = fig.add_subplot(gs[1, 1])
                    self.create_partial_regression_plot(ax4, theme, var_index=1)
                    fig.tight_layout()
                else:
                    fig = Figure(figsize=(8, 6))
                    gs = GridSpec(2, 2, figure=fig)
                    ax1 = fig.add_subplot(gs[:, 0])
                    self.create_correlation_heatmap(ax1, theme)
                    for i in range(min(2, len(self.x_cols))):
                        ax = fig.add_subplot(gs[i, 1])
                        self.create_partial_regression_plot(ax, theme, var_index=i)
                    fig.tight_layout()
        except Exception as e:
            fig = Figure(figsize=(6, 4))
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, f'Error al generar gráficos:\n{e}', ha='center', va='center')
            ax.set_axis_off()
        self.display_graph(fig)

    def create_simple_regression_plot(self, theme):
        fig = Figure(figsize=(6, 5))
        ax = fig.add_subplot(111)
        x_data = self.df[self.x_cols[0]]
        y_data = self.df[self.y_col]
        mask = x_data.notnull() & y_data.notnull()
        x_data = x_data[mask]
        y_data = y_data[mask]
        ax.scatter(x_data, y_data, label='Datos observados', alpha=0.8)
        try:
            sorted_idx = np.argsort(x_data.values)
            x_sorted = x_data.values[sorted_idx]
            X_sorted = sm.add_constant(pd.DataFrame({self.x_cols[0]: x_sorted}))
            y_sorted_pred = self.model.predict(X_sorted)
            ax.plot(x_sorted, y_sorted_pred, linewidth=2, label='Línea de regresión')
        except Exception:
            pass
        params = self.model.params.to_dict()
        eq = self.build_equation_string(params)
        ax.text(0.02, 0.98, eq, transform=ax.transAxes, fontsize=9, va='top', bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))
        ax.set_xlabel(self.x_cols[0])
        ax.set_ylabel(self.y_col)
        ax.set_title('Regresión Lineal Simple')
        ax.legend()
        ax.grid(True)
        fig.tight_layout()
        return fig

    def create_correlation_heatmap(self, ax, theme):
        corr_matrix = self.df.corr()
        sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', ax=ax, linewidths=0.5, cbar_kws={'label': 'Correlación'})
        ax.set_title('Matriz de Correlación')

    def create_3d_scatter_plot(self, ax, theme):
        x1 = self.df[self.x_cols[0]]
        x2 = self.df[self.x_cols[1]]
        y = self.df[self.y_col]
        mask = x1.notnull() & x2.notnull() & y.notnull()
        x1 = x1[mask]; x2 = x2[mask]; y = y[mask]
        ax.scatter(x1, x2, y, marker='o', alpha=0.7)
        x1_range = np.linspace(x1.min(), x1.max(), 20)
        x2_range = np.linspace(x2.min(), x2.max(), 20)
        x1_grid, x2_grid = np.meshgrid(x1_range, x2_range)
        X_pred = pd.DataFrame({self.x_cols[0]: x1_grid.ravel(), self.x_cols[1]: x2_grid.ravel()})
        X_pred = sm.add_constant(X_pred)
        y_pred = self.model.predict(X_pred).values.reshape(x1_grid.shape)
        try:
            ax.plot_surface(x1_grid, x2_grid, y_pred, alpha=0.4)
        except Exception:
            pass
        ax.set_xlabel(self.x_cols[0])
        ax.set_ylabel(self.x_cols[1])
        ax.set_zlabel(self.y_col)
        ax.set_title('Regresión Múltiple 3D')

    def create_partial_regression_plot(self, ax, theme, var_index):
        if var_index >= len(self.x_cols):
            ax.axis('off'); return
        x_var = self.x_cols[var_index]
        x_data = self.df[x_var]
        y_data = self.df[self.y_col]
        mask = x_data.notnull() & y_data.notnull()
        x_data = x_data[mask]; y_data = y_data[mask]
        other = [c for c in self.x_cols if c != x_var]
        if other:
            y_resid = sm.OLS(y_data, sm.add_constant(self.df[other].loc[mask])).fit().resid
            x_resid = sm.OLS(x_data, sm.add_constant(self.df[other].loc[mask])).fit().resid
        else:
            y_resid = y_data - np.mean(y_data)
            x_resid = x_data - np.mean(x_data)
        ax.scatter(x_resid, y_resid, alpha=0.7)
        partial_model = sm.OLS(y_resid, sm.add_constant(x_resid)).fit()
        x_sorted = np.sort(x_resid)
        Xs = sm.add_constant(pd.DataFrame({x_var: x_sorted}))
        ax.plot(x_sorted, partial_model.predict(Xs), linewidth=2)
        ax.set_xlabel(f'Residuos de {x_var}')
        ax.set_ylabel(f'Residuos de {self.y_col}')
        ax.set_title(f'Regresión parcial: {x_var}')
        ax.grid(True)

    def display_graph(self, fig):
        graphs_tab = self.notebook.winfo_children()[2]
        self.graph_canvas = FigureCanvasTkAgg(fig, graphs_tab)
        self.graph_canvas.draw()
        self.graph_canvas.get_tk_widget().pack(expand=True, fill=tk.BOTH)

    def add_row(self):
        new_row = {col: np.nan for col in self.df.columns}
        self.df = pd.concat([self.df, pd.DataFrame([new_row])], ignore_index=True)
        self.refresh_data()

    def remove_row(self):
        if len(self.df) > 0:
            self.df = self.df.iloc[:-1].reset_index(drop=True)
            self.refresh_data()

    def add_column(self):
        new_col = f'X{len(self.x_cols)+1}'
        self.x_cols.append(new_col)
        self.df[new_col] = np.nan
        self.refresh_data()

    def remove_column(self):
        if len(self.x_cols) > 1:
            removed = self.x_cols.pop()
            if removed in self.df.columns:
                self.df.drop(columns=removed, inplace=True)
            self.refresh_data()

    def refresh_data(self):
        try:
            if self.table and hasattr(self.table, 'model'):
                self.table.model.df = self.df.copy()
                self.table.redraw()
            if hasattr(self, 'var_selector'):
                cols = list(self.df.columns)
                self.var_selector['values'] = cols
            # optionally redraw graphs
        except Exception:
            pass

    def import_csv(self):
        file_path = filedialog.askopenfilename(title="Seleccionar archivo CSV", filetypes=[("CSV files", "*.csv"), ("Todos", "*.*")])
        if not file_path:
            return
        try:
            new_df = None
            for enc in ['utf-8', 'latin1', 'cp1252']:
                try:
                    new_df = pd.read_csv(file_path, encoding=enc)
                    break
                except Exception:
                    new_df = None
            if new_df is None:
                raise ValueError("No se pudo leer el CSV")
            if self.current_mode is None:
                self.setup_from_imported_data(new_df)
            else:
                self.adapt_imported_data(new_df)
        except Exception as e:
            messagebox.showerror("Error de importación", f"No se pudo cargar el archivo:\n{e}")

    def setup_from_imported_data(self, new_df):
        num_cols = len(new_df.columns)
        if num_cols < 2:
            messagebox.showerror("Error", "El archivo debe tener al menos 2 columnas (X y Y).")
            return
        dialog = tk.Toplevel(self.root)
        dialog.title("Configurar análisis desde CSV")
        dialog.transient(self.root)
        dialog.grab_set()
        content_frame = ttk.Frame(dialog, padding=10)
        content_frame.pack(fill=tk.BOTH, expand=True)
        ttk.Label(content_frame, text=f"Archivo con {len(new_df)} filas y {num_cols} columnas").grid(row=0, column=0, columnspan=2, pady=5)
        ttk.Label(content_frame, text="Variable dependiente (Y):").grid(row=1, column=0, sticky='w')
        y_var = tk.StringVar(value=new_df.columns[-1])
        y_combo = ttk.Combobox(content_frame, textvariable=y_var, values=list(new_df.columns), state='readonly')
        y_combo.grid(row=1, column=1, pady=5, padx=5)
        ttk.Label(content_frame, text="Variables independientes (X):").grid(row=2, column=0, sticky='nw')
        x_frame = ttk.Frame(content_frame)
        x_frame.grid(row=2, column=1, sticky='w')
        x_vars = {}
        for col in new_df.columns:
            if col != y_var.get():
                var = tk.BooleanVar(value=True)
                cb = ttk.Checkbutton(x_frame, text=col, variable=var)
                cb.pack(anchor='w')
                x_vars[col] = var
        def apply_config():
            selected_y = y_var.get()
            selected_x = [col for col, var in x_vars.items() if var.get() and col != selected_y]
            if not selected_x:
                messagebox.showwarning("Advertencia", "Debe seleccionar al menos una variable independiente")
                return
            self.y_col = 'Y'
            self.x_cols = [f'X{i+1}' for i in range(len(selected_x))]
            new_data = {}
            for i, col in enumerate(selected_x):
                new_data[self.x_cols[i]] = pd.to_numeric(new_df[col], errors='coerce')
            new_data[self.y_col] = pd.to_numeric(new_df[selected_y], errors='coerce')
            self.df = pd.DataFrame(new_data)
            self.current_mode = 'simple' if len(self.x_cols) == 1 else 'multi'
            dialog.destroy()
            self.setup_workspace(self.current_mode)
            self.refresh_data()
            messagebox.showinfo("Importación exitosa", f"Datos cargados correctamente ({len(self.df)} registros). Variables X: {', '.join(selected_x)} Y: {selected_y}")
        btn_frame = ttk.Frame(content_frame)
        btn_frame.grid(row=3, column=0, columnspan=2, pady=10)
        ttk.Button(btn_frame, text="Cancelar", command=dialog.destroy).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Aplicar", command=apply_config).pack(side=tk.LEFT, padx=5)

    def adapt_imported_data(self, new_df):
        required_cols = self.x_cols + [self.y_col]
        num_required = len(required_cols)
        num_available = len(new_df.columns)
        if num_available < num_required:
            messagebox.showerror("Error", f"El archivo debe tener al menos {num_required} columnas (requeridas: {', '.join(required_cols)})")
            return
        dialog = tk.Toplevel(self.root)
        dialog.title("Mapear columnas del CSV")
        dialog.transient(self.root)
        dialog.grab_set()
        content_frame = ttk.Frame(dialog, padding=10)
        content_frame.pack(fill=tk.BOTH, expand=True)
        ttk.Label(content_frame, text="Mapear columnas del CSV a las variables actuales").grid(row=0, column=0, columnspan=2, pady=5)
        mappings = {}
        for i, req_col in enumerate(required_cols):
            ttk.Label(content_frame, text=f"{req_col}:").grid(row=i+1, column=0, sticky='w', pady=3)
            var = tk.StringVar(value=new_df.columns[min(i, len(new_df.columns)-1)])
            combo = ttk.Combobox(content_frame, textvariable=var, values=list(new_df.columns), state='readonly')
            combo.grid(row=i+1, column=1, pady=3, padx=5)
            mappings[req_col] = var
        def apply_mapping():
            selected_cols = [mappings[c].get() for c in required_cols]
            if len(selected_cols) != len(set(selected_cols)):
                messagebox.showwarning("Advertencia", "No puede mapear dos variables a la misma columna")
                return
            new_data = {}
            for req_col in required_cols:
                csv_col = mappings[req_col].get()
                new_data[req_col] = pd.to_numeric(new_df[csv_col], errors='coerce')
            self.df = pd.DataFrame(new_data)
            dialog.destroy()
            self.refresh_data()
            messagebox.showinfo("Importación exitosa", f"Datos cargados correctamente ({len(self.df)} registros importados)")
        btn_frame = ttk.Frame(content_frame)
        btn_frame.grid(row=len(required_cols)+1, column=0, columnspan=2, pady=10)
        ttk.Button(btn_frame, text="Cancelar", command=dialog.destroy).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Aplicar", command=apply_mapping).pack(side=tk.LEFT, padx=5)

    def export_csv(self):
        file_path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV files", "*.csv"), ("Todos", "*.*")])
        if not file_path:
            return
        try:
            self.df.to_csv(file_path, index=False, float_format="%.8g")
            messagebox.showinfo("Exportación", "CSV guardado correctamente.")
        except Exception as e:
            messagebox.showerror("Error de exportación", f"No se pudo guardar el archivo:\n{e}")

    def export_results(self):
        file_path = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Text", "*.txt"), ("Todos", "*.*")])
        if not file_path:
            return
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write("=== ESTADÍSTICAS DESCRIPTIVAS ===\n")
                for item in self.stats_table.get_children():
                    f.write(str(self.stats_table.item(item)['values']) + "\n")
                f.write("\n=== RESULTADOS DE REGRESIÓN ===\n")
                f.write(self.results_text.get(1.0, tk.END))
                if self.prediction_history:
                    f.write("\n=== PREDICCIONES REALIZADAS ===\n")
                    for p in self.prediction_history:
                        f.write(str(p) + "\n")
            messagebox.showinfo("Exportación", "Resultados guardados correctamente.")
        except Exception as e:
            messagebox.showerror("Error de exportación", f"No se pudo guardar resultados:\n{e}")

    def toggle_theme(self, theme_name):
        self.current_theme = theme_name
        self.root.configure(bg=self.themes[self.current_theme]['bg'])
        self.update_styles()
        if self.table:
            self.apply_table_theme()
        if self.model is not None:
            self.update_graphs()

    def reset_analysis(self):
        self.df = pd.DataFrame()
        self.x_cols = []
        self.y_col = 'Y'
        self.model = None
        self.prediction_history = []
        self.create_welcome_screen()

    def show_quick_guide(self):
        guide = ("Guía Rápida:\n"
                 "1. Seleccione Regresión Simple o Múltiple.\n"
                 "2. Ingrese datos manualmente o importe CSV.\n"
                 "3. Configure columnas al importar.\n"
                 "4. Calcule Regresión y revise resultados.\n"
                 "5. Use 'Predecir' para ingresar X y obtener Y (modelo ya calculado).\n"
                 "6. Exporte CSV o resultados cuando necesite.")
        messagebox.showinfo("Guía Rápida", guide)

    def load_quick_example(self):
        try:
            if self.current_mode == 'simple':
                example_data = {'X': [1,2,3,4,5,6,7,8,9,10], 'Y':[2.1,3.9,6.2,8.1,9.8,12.3,14.1,16.2,18.1,20.0]}
            else:
                example_data = {'X1':[1,2,3,4,5,6,7,8,9,10], 'X2':[5,4,3,2,1,5,4,3,2,1], 'Y':[3.2,4.8,6.5,7.8,9.1,10.5,12.1,13.8,15.2,16.9]}
                self.x_cols = ['X1','X2']
            self.df = pd.DataFrame(example_data)
            self.refresh_data()
            messagebox.showinfo("Ejemplo", "Datos de ejemplo cargados.")
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo cargar ejemplo: {e}")

    def clear_widgets(self):
        widgets_to_destroy = [self.table, self.notebook, self.graph_canvas]
        for widget in widgets_to_destroy:
            if widget:
                try:
                    widget.destroy()
                except:
                    pass
        self.table = None
        self.notebook = None
        self.graph_canvas = None
        for widget in self.root.winfo_children():
            if not isinstance(widget, tk.Menu):
                try:
                    widget.destroy()
                except:
                    pass


# ---------- main ----------
if __name__ == "__main__":
    # scipy.stats import for possible modes; imported here to avoid hard dependency when module loaded
    try:
        from scipy import stats  # used by some older helper functions if needed
    except Exception:
        pass
    root = tk.Tk()
    app = RegressionAnalyzerPro(root)
    root.mainloop()

    # ---------- Pestaña Datos ----------
    def create_data_tab(self):
        data_tab = ttk.Frame(self.notebook)
        self.notebook.add(data_tab, text="📋 Datos")

        toolbar = ttk.Frame(data_tab)
        toolbar.pack(fill=tk.X, padx=self.scale(5), pady=self.scale(5))

        self.create_table_controls(toolbar)
        self.initialize_table(data_tab)

    def create_table_controls(self, parent):
        ttk.Button(parent, text="➕ Agregar Fila", command=self.add_row, style='Secondary.TButton').pack(side=tk.LEFT, padx=2)
        ttk.Button(parent, text="➖ Eliminar Fila", command=self.remove_row, style='Secondary.TButton').pack(side=tk.LEFT, padx=2)

        if self.current_mode == 'multi':
            ttk.Button(parent, text="📑 Agregar Columna", command=self.add_column, style='Secondary.TButton').pack(side=tk.LEFT, padx=2)
            ttk.Button(parent, text="🗑 Eliminar Columna", command=self.remove_column, style='Secondary.TButton').pack(side=tk.LEFT, padx=2)

        ttk.Button(parent, text="🔄 Actualizar Datos", command=self.refresh_data, style='Accent.TButton').pack(side=tk.RIGHT, padx=2)
        ttk.Button(parent, text="🔁 Limpiar NaN", command=self.dropna_prompt, style='Secondary.TButton').pack(side=tk.RIGHT, padx=2)

    def dropna_prompt(self):
        if messagebox.askyesno("Limpiar datos", "¿Desea eliminar filas con valores faltantes (NaN)?"):
            self.df = self.df.dropna().reset_index(drop=True)
            self.refresh_data()

    def initialize_table(self, parent):
        table_frame = ttk.Frame(parent)
        table_frame.pack(expand=True, fill=tk.BOTH, padx=self.scale(5), pady=self.scale(5))

        # Table de pandastable
        self.table = Table(table_frame, dataframe=self.df, showtoolbar=True, showstatusbar=True, editable=True)
        self.table.show()
        self.apply_table_theme()

        # pega ctrl+v manejado por el propio pandastable, dejamos paste handler opcional
        # self.table.bind("<Control-v>", self.handle_paste)

    # ---------- Resultados ----------
    def create_results_tab(self):
        results_tab = ttk.Frame(self.notebook)
        self.notebook.add(results_tab, text="📊 Resultados")

        main_frame = ttk.Frame(results_tab)
        main_frame.pack(expand=True, fill=tk.BOTH)

        stats_frame = ttk.LabelFrame(main_frame, text="Estadísticas Descriptivas", padding=10)
        stats_frame.pack(fill=tk.X, padx=5, pady=5)

        self.stats_table = ttk.Treeview(stats_frame, columns=('Variable', 'Media', 'Mediana', 'Desv', 'IQR', 'Min', 'Max'),
                                        show='headings', height=5)
        for col in self.stats_table['columns']:
            self.stats_table.heading(col, text=col)
        self.stats_table.pack(expand=True, fill=tk.BOTH)

        reg_frame = ttk.LabelFrame(main_frame, text="Resultados de Regresión", padding=10)
        reg_frame.pack(expand=True, fill=tk.BOTH, padx=5, pady=5)

        self.results_text = tk.Text(reg_frame, wrap=tk.WORD, font=('Consolas', self.scale(10)))
        scrollbar = ttk.Scrollbar(reg_frame, command=self.results_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.results_text.config(yscrollcommand=scrollbar.set)
        self.results_text.pack(expand=True, fill=tk.BOTH)

    # ---------- Distribuciones ----------
    def create_distribution_tab(self):
        dist_tab = ttk.Frame(self.notebook)
        self.notebook.add(dist_tab, text="📉 Distribución")

        main_frame = ttk.Frame(dist_tab)
        main_frame.pack(expand=True, fill=tk.BOTH, padx=10, pady=10)

        control_frame = ttk.Frame(main_frame)
        control_frame.pack(fill=tk.X, pady=5)

        ttk.Label(control_frame, text="Variable:").pack(side=tk.LEFT, padx=5)
        self.var_selector = ttk.Combobox(control_frame, state='readonly')
        self.var_selector.pack(side=tk.LEFT, padx=5)
        self.var_selector.bind('<<ComboboxSelected>>', self.update_distribution_plots)

        ttk.Label(control_frame, text="Número de bins:").pack(side=tk.LEFT, padx=5)
        self.bins_slider = ttk.Scale(control_frame, from_=5, to=50, orient=tk.HORIZONTAL, command=lambda e: self.on_bins_change())
        self.bins_slider.set(self.bins)
        self.bins_slider.pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)

        self.bins_label = ttk.Label(control_frame, text=f"{self.bins}")
        self.bins_label.pack(side=tk.LEFT, padx=5)

        graph_frame = ttk.Frame(main_frame)
        graph_frame.pack(expand=True, fill=tk.BOTH, pady=5)

        self.dist_fig = Figure(figsize=(6, 4))
        self.dist_ax = self.dist_fig.add_subplot(111)
        self.dist_canvas = FigureCanvasTkAgg(self.dist_fig, graph_frame)
        self.dist_canvas.get_tk_widget().pack(expand=True, fill=tk.BOTH)

        table_frame = ttk.Frame(main_frame)
        table_frame.pack(fill=tk.BOTH, expand=True, pady=5)

        self.freq_table = ttk.Treeview(table_frame, columns=('Intervalo', 'Frecuencia', 'Frec. Relativa'), show='headings', height=5)
        for col in self.freq_table['columns']:
            self.freq_table.heading(col, text=col)
        self.freq_table.pack(expand=True, fill=tk.BOTH)

    def on_bins_change(self):
        self.bins = int(float(self.bins_slider.get()))
        self.bins_label.config(text=f"{self.bins}")
        self.update_distribution_plots()

    def update_distribution_plots(self, event=None):
        if not hasattr(self, 'var_selector') or not hasattr(self, 'dist_ax'):
            return
        selected_var = self.var_selector.get()
        if not selected_var or selected_var not in self.df.columns:
            return
        data = self.df[selected_var].dropna()
        if data.empty:
            return
        self.dist_ax.clear()
        counts, bins, patches = self.dist_ax.hist(data, bins=self.bins, alpha=0.6, edgecolor='black', density=False)
        bin_centers = 0.5 * (bins[:-1] + bins[1:])
        self.dist_ax.plot(bin_centers, counts, marker='o', linestyle='-')
        self.dist_ax.set_title(f'Distribución de {selected_var}')
        self.dist_canvas.draw()
        self.update_frequency_table(data, bins, counts)

    def update_frequency_table(self, data, bins, counts):
        for item in self.freq_table.get_children():
            self.freq_table.delete(item)
        total = sum(counts) if len(counts) else 1
        for i in range(len(counts)):
            interval = f"{bins[i]:.4f} - {bins[i+1]:.4f}"
            self.freq_table.insert('', 'end', values=(interval, int(counts[i]), f"{counts[i]/total:.4f}"))

    # ---------- Pestaña Gráficos (y predicción) ----------
    def create_graphs_tab(self):
        graphs_tab = ttk.Frame(self.notebook)
        self.notebook.add(graphs_tab, text="📈 Gráficos")
        # espacio para canvas (creado por display_graph)
        bottom_bar = ttk.Frame(self.root)
        bottom_bar.pack(fill=tk.X, padx=5, pady=5)
        ttk.Button(bottom_bar, text="⚙ Calcular Regresión", command=self.calculate_regression, style='Accent.TButton').pack(side=tk.RIGHT, padx=3)
        ttk.Button(bottom_bar, text="🔮 Predecir", command=self.open_prediction_dialog, style='Secondary.TButton').pack(side=tk.RIGHT, padx=3)
        ttk.Button(bottom_bar, text="💾 Exportar Resultados", command=self.export_results, style='Secondary.TButton').pack(side=tk.RIGHT, padx=3)
        ttk.Button(bottom_bar, text="📉 Calcular Estadísticas", command=self.calculate_descriptive_stats, style='Secondary.TButton').pack(side=tk.RIGHT, padx=3)

    def open_prediction_dialog(self):
        if self.model is None:
            messagebox.showwarning("Sin modelo", "Primero calcule la regresión para usar el predictor.")
            return

        dialog = tk.Toplevel(self.root)
        dialog.title("Predictor — Ingrese valores de X")
        dialog.transient(self.root)
        dialog.grab_set()
        entries = {}

        frame = ttk.Frame(dialog, padding=10)
        frame.pack(fill=tk.BOTH, expand=True)

        for i, x in enumerate(self.x_cols):
            ttk.Label(frame, text=f"{x}:").grid(row=i, column=0, sticky='w', padx=5, pady=5)
            var = tk.StringVar(value="")
            e = ttk.Entry(frame, textvariable=var)
            e.grid(row=i, column=1, padx=5, pady=5)
            entries[x] = var

        def do_predict():
            try:
                # construir vector con constantes
                x_vals = []
                for x in self.x_cols:
                    v = entries[x].get().strip()
                    if v == "":
                        raise ValueError(f"Falta valor para {x}")
                    x_vals.append(float(v))
                X_pred = sm.add_constant(pd.DataFrame([x_vals], columns=self.x_cols))
                yhat = float(self.model.predict(X_pred)[0])
                # guardar historial
                rec = {col: float(val) for col, val in zip(self.x_cols, x_vals)}
                rec['Y_pred'] = yhat
                self.prediction_history.append(rec)
                messagebox.showinfo("Predicción", f"Predicción Y = {yhat:.4f}")
                dialog.destroy()
                # añadir punto de predicción al dataframe de display (opcional)
                self.plot_prediction_point(rec)
            except Exception as e:
                messagebox.showerror("Error en predicción", str(e))

        ttk.Button(frame, text="Predecir", command=do_predict, style='Primary.TButton').grid(row=len(self.x_cols), column=0, columnspan=2, pady=10)

    def plot_prediction_point(self, rec):
        # Añadir punto de predicción en la gráfica actual (si es simple)
        if self.model is None:
            return
        if self.current_mode == 'simple' and len(self.x_cols) == 1:
            try:
                x_val = rec[self.x_cols[0]]
                y_val = rec['Y_pred']
                # agregar a df para mostrar punto (sin afectar exportación a menos que el usuario lo guarde)
                # añadimos como fila temporal 'PREDICT' (no sobrescribir)
                if 'is_prediction' not in self.df.columns:
                    self.df['is_prediction'] = False
                new_row = {**{c: np.nan for c in self.df.columns}, 'is_prediction': True}
                new_row[self.x_cols[0]] = x_val
                new_row[self.y_col] = y_val
                self.df = pd.concat([self.df, pd.DataFrame([new_row])], ignore_index=True, sort=False)
                self.refresh_data()
                self.update_graphs()
            except Exception as e:
                print("Error al plotear predicción:", e)

    # ---------- Toolbar acciones ----------
    def create_toolbar(self):
        # Dejamos la barra inferior creada en create_graphs_tab
        pass

    # ---------- Estadísticas ----------
    def calculate_descriptive_stats(self):
        try:
            self.update_dataframe()
            # no requerimos y para calcular stats generales
            if self.df.empty:
                raise ValueError("DataFrame vacío")
            stats_data = []
            for col in self.df.columns:
                if self.df[col].dtype.kind in 'bifc':
                    data = self.df[col].dropna()
                    if data.empty:
                        continue
                    mean = np.mean(data)
                    median = np.median(data)
                    std = np.std(data, ddof=1) if len(data) > 1 else 0.0
                    q75, q25 = np.percentile(data, [75, 25])
                    iqr = q75 - q25
                    min_val = np.min(data)
                    max_val = np.max(data)
                    stats_data.append((col, f"{mean:.4f}", f"{median:.4f}", f"{std:.4f}", f"{iqr:.4f}", f"{min_val:.4f}", f"{max_val:.4f}"))

            for item in self.stats_table.get_children():
                self.stats_table.delete(item)
            for row in stats_data:
                self.stats_table.insert('', 'end', values=row)

            # actualizar combobox de distribución
            if hasattr(self, 'var_selector'):
                cols = list(self.df.columns)
                self.var_selector['values'] = cols
                if cols:
                    self.var_selector.current(0)
            messagebox.showinfo("Estadísticas", "Estadísticas descriptivas calculadas.")
        except Exception as e:
            messagebox.showerror("Error", f"No se pudieron calcular estadísticas: {e}")

    # ---------- Regresión ----------
    def calculate_regression(self):
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=ValueWarning)
                self.update_dataframe()
                self.validate_data()
                if len(self.df) <= len(self.x_cols) + 1:
                    raise ValueError("No hay suficientes observaciones para el número de variables seleccionadas")

                X = sm.add_constant(self.df[self.x_cols])
                y = self.df[self.y_col]

                with np.errstate(divide='ignore', invalid='ignore'):
                    self.model = sm.OLS(y, X).fit()

                if self.model is None:
                    raise ValueError("No se pudo ajustar el modelo")
                # mostrar resultados y gráficos
                self.show_results()
                self.update_graphs()
                self.calculate_descriptive_stats()
                messagebox.showinfo("Análisis completado", "Regresión calculada exitosamente!")
        except Exception as e:
            self.model = None
            messagebox.showerror("Error en el cálculo", f"Error: {e}")

    def update_dataframe(self):
        try:
            if hasattr(self.table, 'model') and hasattr(self.table.model, 'df'):
                # sincroniza desde la tabla pandastable
                self.df = self.table.model.df.copy()
            # intentamos convertir todo a numérico (mantener columnas no numéricas si existen)
            numeric = self.df.apply(pd.to_numeric, errors='coerce')
            # sustituimos las columnas numéricas convertidas, manteniendo otras (si las hay)
            for col in numeric.columns:
                self.df[col] = numeric[col]
            # quitamos filas completamente NaN
            self.df = self.df.dropna(how='all').reset_index(drop=True)
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo actualizar los datos: {e}")
            self.df = pd.DataFrame()

    def validate_data(self, require_y=True):
        if self.df.empty:
            raise ValueError("El dataset está vacío después de la limpieza")
        if require_y and self.y_col not in self.df.columns:
            raise ValueError(f"No se encontró la columna dependiente '{self.y_col}'")
        for col in self.x_cols + ([self.y_col] if require_y else []):
            if col not in self.df.columns:
                raise ValueError(f"Falta la columna requerida: {col}")
        # al menos dos filas válidas
        if len(self.df.dropna()) < 2:
            raise ValueError("Se requieren al menos 2 filas de datos válidos")
        # varianza no nula
        if (self.df[self.x_cols].var().fillna(0) == 0).any():
            raise ValueError("Al menos una variable independiente tiene varianza cero")
        if require_y and self.df[self.y_col].var() == 0:
            raise ValueError("La variable dependiente tiene varianza cero")
        # multicolinealidad perfecta
        corr_matrix = self.df[self.x_cols].corr().abs()
        if corr_matrix.shape[0] > 1:
            if (corr_matrix.values[np.triu_indices_from(corr_matrix, k=1)] > 0.999).any():
                raise ValueError("Existe multicolinealidad perfecta entre variables independientes")

    def show_results(self):
        if self.results_text is None:
            return
        self.results_text.delete(1.0, tk.END)
        report = []
        if self.model is None:
            report.append("No hay modelo calculado.")
            self.results_text.insert(tk.END, "\n".join(report))
            return
        report.append("=== RESULTADOS DE REGRESIÓN ===")
        report.append(f"Observaciones: {int(self.model.nobs)}")
        try:
            report.append(f"R²: {self.model.rsquared:.4f}")
            report.append(f"R² Ajustado: {self.model.rsquared_adj:.4f}")
        except:
            report.append("R²: No calculable")
        try:
            y = self.model.model.endog
            y_pred = self.model.predict()
            report.append(f"MAE: {mean_absolute_error(y, y_pred):.4f}")
            mse = mean_squared_error(y, y_pred)
            report.append(f"MSE: {mse:.4f}")
            report.append(f"RMSE: {np.sqrt(mse):.4f}")
        except:
            pass
        try:
            report.append(f"AIC: {self.model.aic:.2f}")
            report.append(f"BIC: {self.model.bic:.2f}")
        except:
            pass

        report.append("\nCOEFICIENTES:")
        # parámetros
        params = self.model.params.to_dict()
        for k, v in params.items():
            report.append(f"{k}: {v:.6f}")

        # ecuación (forma legible)
        eq = self.build_equation_string(params)
        report.append("\nECUACIÓN:")
        report.append(eq)

        # VIF si es múltiple
        if self.current_mode == 'multi':
            try:
                vif_data = {}
                for i, col in enumerate(self.x_cols):
                    vif = variance_inflation_factor(self.df[self.x_cols].values, i)
                    vif_data[col] = float(vif)
                report.append("\nVIF:")
                for c, val in vif_data.items():
                    report.append(f"{c}: {val:.4f}")
            except Exception as e:
                report.append(f"\nVIF: no calculable ({e})")

        self.results_text.insert(tk.END, "\n".join(report))

    def build_equation_string(self, params):
        # construye "Y = b0 + b1*X1 + b2*X2 ..."
        terms = []
        const = params.get('const') or params.get('Intercept') or params.get('Const') or 0.0
        terms.append(f"{const:.6f}")
        for x in self.x_cols:
            coef = params.get(x, 0.0)
            terms.append(f"{coef:.6f}*{x}")
        eq = "Y = " + " + ".join(terms)
        # simplificar signos
        eq = eq.replace("+ -", "- ")
        return eq

    # ---------- Gráficos ----------
    def update_graphs(self):
        if not hasattr(self, 'notebook') or len(self.notebook.winfo_children()) < 3:
            return
        # destruir canvas previo
        try:
            graphs_tab = self.notebook.winfo_children()[2]
            for w in graphs_tab.winfo_children():
                w.destroy()
        except:
            return

        theme = self.themes[self.current_theme]
        try:
            if self.model is None:
                fig = Figure(figsize=(6, 4))
                ax = fig.add_subplot(111)
                ax.text(0.5, 0.5, 'No hay datos para graficar', ha='center', va='center')
                ax.set_axis_off()
            elif self.current_mode == 'simple':
                fig = self.create_simple_regression_plot(theme)
            else:
                # múltiple
                if len(self.x_cols) == 2:
                    fig = Figure(figsize=(8, 6))
                    gs = GridSpec(2, 2, figure=fig)
                    ax1 = fig.add_subplot(gs[0, 0])
                    self.create_correlation_heatmap(ax1, theme)
                    ax2 = fig.add_subplot(gs[0, 1], projection='3d')
                    self.create_3d_scatter_plot(ax2, theme)
                    ax3 = fig.add_subplot(gs[1, 0])
                    self.create_partial_regression_plot(ax3, theme, var_index=0)
                    ax4 = fig.add_subplot(gs[1, 1])
                    self.create_partial_regression_plot(ax4, theme, var_index=1)
                    fig.tight_layout()
                else:
                    fig = Figure(figsize=(8, 6))
                    gs = GridSpec(2, 2, figure=fig)
                    ax1 = fig.add_subplot(gs[:, 0])
                    self.create_correlation_heatmap(ax1, theme)
                    for i in range(min(2, len(self.x_cols))):
                        ax = fig.add_subplot(gs[i, 1])
                        self.create_partial_regression_plot(ax, theme, var_index=i)
                    fig.tight_layout()
        except Exception as e:
            fig = Figure(figsize=(6, 4))
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, f'Error al generar gráficos:\n{e}', ha='center', va='center')
            ax.set_axis_off()

        self.display_graph(fig)

    def create_simple_regression_plot(self, theme):
        fig = Figure(figsize=(6, 5))
        ax = fig.add_subplot(111)
        x_data = self.df[self.x_cols[0]]
        y_data = self.df[self.y_col]

        # Remove NaNs for plotting
        mask = x_data.notnull() & y_data.notnull()
        x_data = x_data[mask]
        y_data = y_data[mask]

        ax.scatter(x_data, y_data, label='Datos observados', alpha=0.8)

        # Para la línea: ordenar x para trazar una línea suave
        try:
            X = sm.add_constant(self.df[self.x_cols])
            y_pred_all = self.model.predict(X)
            # trazar línea con x ordenado
            sorted_idx = np.argsort(x_data.values)
            x_sorted = x_data.values[sorted_idx]
            # predecir sobre x_sorted
            X_sorted = sm.add_constant(pd.DataFrame({self.x_cols[0]: x_sorted}))
            y_sorted_pred = self.model.predict(X_sorted)
            ax.plot(x_sorted, y_sorted_pred, linewidth=2, label='Línea de regresión')
        except Exception as e:
            print("No se pudo trazar línea de regresión:", e)

        # mostrar ecuación en la gráfica
        params = self.model.params.to_dict()
        eq = self.build_equation_string(params)
        # colocar ecuación en la esquina superior izquierda con background
        ax.text(0.02, 0.98, eq, transform=ax.transAxes, fontsize=9, va='top',
                bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))

        ax.set_xlabel(self.x_cols[0])
        ax.set_ylabel(self.y_col)
        ax.set_title('Regresión Lineal Simple')
        ax.legend()
        ax.grid(True)
        fig.tight_layout()
        return fig

    def create_correlation_heatmap(self, ax, theme):
        corr_matrix = self.df.corr()
        sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', ax=ax, linewidths=0.5, cbar_kws={'label': 'Correlación'})
        ax.set_title('Matriz de Correlación')

    def create_3d_scatter_plot(self, ax, theme):
        x1 = self.df[self.x_cols[0]]
        x2 = self.df[self.x_cols[1]]
        y = self.df[self.y_col]
        mask = x1.notnull() & x2.notnull() & y.notnull()
        x1 = x1[mask]; x2 = x2[mask]; y = y[mask]

        ax.scatter(x1, x2, y, marker='o', alpha=0.7)

        # superficie de regresión (malla)
        x1_range = np.linspace(x1.min(), x1.max(), 20)
        x2_range = np.linspace(x2.min(), x2.max(), 20)
        x1_grid, x2_grid = np.meshgrid(x1_range, x2_range)
        X_pred = pd.DataFrame({self.x_cols[0]: x1_grid.ravel(), self.x_cols[1]: x2_grid.ravel()})
        X_pred = sm.add_constant(X_pred)
        y_pred = self.model.predict(X_pred).values.reshape(x1_grid.shape)
        ax.plot_surface(x1_grid, x2_grid, y_pred, alpha=0.4)

        ax.set_xlabel(self.x_cols[0])
        ax.set_ylabel(self.x_cols[1])
        ax.set_zlabel(self.y_col)
        ax.set_title('Regresión Múltiple 3D')

    def create_partial_regression_plot(self, ax, theme, var_index):
        if var_index >= len(self.x_cols):
            ax.axis('off'); return
        x_var = self.x_cols[var_index]
        x_data = self.df[x_var]
        y_data = self.df[self.y_col]
        mask = x_data.notnull() & y_data.notnull()
        x_data = x_data[mask]; y_data = y_data[mask]
        other = [c for c in self.x_cols if c != x_var]
        if other:
            y_resid = sm.OLS(y_data, sm.add_constant(self.df[other].loc[mask])).fit().resid
            x_resid = sm.OLS(x_data, sm.add_constant(self.df[other].loc[mask])).fit().resid
        else:
            y_resid = y_data - np.mean(y_data)
            x_resid = x_data - np.mean(x_data)

        ax.scatter(x_resid, y_resid, alpha=0.7)
        partial_model = sm.OLS(y_resid, sm.add_constant(x_resid)).fit()
        x_sorted = np.sort(x_resid)
        Xs = sm.add_constant(pd.DataFrame({x_var: x_sorted}))
        ax.plot(x_sorted, partial_model.predict(Xs), linewidth=2)
        ax.set_xlabel(f'Residuos de {x_var}')
        ax.set_ylabel(f'Residuos de {self.y_col}')
        ax.set_title(f'Regresión parcial: {x_var}')
        ax.grid(True)

    def display_graph(self, fig):
        graphs_tab = self.notebook.winfo_children()[2]
        self.graph_canvas = FigureCanvasTkAgg(fig, graphs_tab)
        self.graph_canvas.draw()
        self.graph_canvas.get_tk_widget().pack(expand=True, fill=tk.BOTH)

    # ---------- Operaciones tabla ----------
    def add_row(self):
        new_row = {col: np.nan for col in self.df.columns}
        self.df = pd.concat([self.df, pd.DataFrame([new_row])], ignore_index=True)
        self.refresh_data()

    def remove_row(self):
        if len(self.df) > 0:
            self.df = self.df.iloc[:-1].reset_index(drop=True)
            self.refresh_data()

    def add_column(self):
        new_col = f'X{len(self.x_cols)+1}'
        self.x_cols.append(new_col)
        self.df[new_col] = np.nan
        self.refresh_data()

    def remove_column(self):
        if len(self.x_cols) > 1:
            removed = self.x_cols.pop()
            if removed in self.df.columns:
                self.df.drop(columns=removed, inplace=True)
            self.refresh_data()

    def refresh_data(self):
        # sincronizamos la tabla pandastable con self.df
        try:
            if self.table and hasattr(self.table, 'model'):
                self.table.model.df = self.df.copy()
                self.table.redraw()
            # actualizar combos y distribuciones
            if hasattr(self, 'var_selector'):
                cols = list(self.df.columns)
                self.var_selector['values'] = cols
            # volver a dibujar gráficos si existe un modelo
            # no forzamos recalculo de modelo aquí
        except Exception as e:
            print("Error al refrescar datos:", e)

    # ---------- Importar CSV robusto ----------
    def import_csv(self):
        file_path = filedialog.askopenfilename(title="Seleccionar archivo CSV", filetypes=[("CSV files", "*.csv"), ("Todos", "*.*")])
        if not file_path:
            return
        try:
            # probamos varias codificaciones y sniffing de delimitador
            tried = []
            def try_read(enc, delim=None):
                tried.append((enc, delim))
                if delim:
                    return pd.read_csv(file_path, encoding=enc, sep=delim)
                else:
                    # intentar sniffer para detectar delimitador
                    with open(file_path, 'rb') as f:
                        sample = f.read(4096)
                    try:
                        # decode sample with enc
                        text = sample.decode(enc, errors='ignore')
                        sniffer = csv.Sniffer()
                        dialect = sniffer.sniff(text)
                        return pd.read_csv(file_path, encoding=enc, sep=dialect.delimiter)
                    except Exception:
                        # fallback to default read_csv (comma)
                        return pd.read_csv(file_path, encoding=enc)
            for enc in ['utf-8', 'latin1', 'cp1252']:
                try:
                    new_df = try_read(enc)
                    break
                except Exception as e:
                    new_df = None
            if new_df is None:
                raise ValueError(f"No se pudo leer el CSV. Intentos: {tried}")

            if new_df.empty or len(new_df.columns) == 0:
                raise ValueError("El archivo CSV está vacío o no tiene columnas válidas")

            # si ya hay workspace, adaptamos; si no, pedimos configuración
            if self.current_mode is not None:
                self.adapt_imported_data(new_df)
            else:
                self.setup_from_imported_data(new_df)
        except Exception as e:
            messagebox.showerror("Error de importación", f"No se pudo cargar el archivo:\n{e}")

    def setup_from_imported_data(self, new_df):
        num_cols = len(new_df.columns)
        if num_cols < 2:
            messagebox.showerror("Error", "El archivo debe tener al menos 2 columnas (X y Y).")
            return

        dialog = tk.Toplevel(self.root)
        dialog.title("Configurar análisis desde CSV")
        dialog.transient(self.root)
        dialog.grab_set()
        content_frame = ttk.Frame(dialog, padding=10)
        content_frame.pack(fill=tk.BOTH, expand=True)

        ttk.Label(content_frame, text=f"Archivo con {len(new_df)} filas y {num_cols} columnas").grid(row=0, column=0, columnspan=2, pady=5)

        ttk.Label(content_frame, text="Variable dependiente (Y):").grid(row=1, column=0, sticky='w')
        y_var = tk.StringVar(value=new_df.columns[-1])
        y_combo = ttk.Combobox(content_frame, textvariable=y_var, values=list(new_df.columns), state='readonly')
        y_combo.grid(row=1, column=1, pady=5, padx=5)

        ttk.Label(content_frame, text="Variables independientes (X):").grid(row=2, column=0, sticky='nw')
        x_frame = ttk.Frame(content_frame)
        x_frame.grid(row=2, column=1, sticky='w')
        x_vars = {}
        for col in new_df.columns:
            if col != y_var.get():
                var = tk.BooleanVar(value=True)
                cb = ttk.Checkbutton(x_frame, text=col, variable=var)
                cb.pack(anchor='w')
                x_vars[col] = var

        def apply_config():
            selected_y = y_var.get()
            selected_x = [col for col, var in x_vars.items() if var.get() and col != selected_y]
            if not selected_x:
                messagebox.showwarning("Advertencia", "Debe seleccionar al menos una variable independiente")
                return
            # renombrar internamente a X1,X2.. e Y
            self.y_col = 'Y'
            self.x_cols = [f'X{i+1}' for i in range(len(selected_x))]
            new_data = {}
            for i, col in enumerate(selected_x):
                new_data[self.x_cols[i]] = pd.to_numeric(new_df[col], errors='coerce')
            new_data[self.y_col] = pd.to_numeric(new_df[selected_y], errors='coerce')
            self.df = pd.DataFrame(new_data)
            self.current_mode = 'simple' if len(self.x_cols) == 1 else 'multi'
            dialog.destroy()
            self.setup_workspace(self.current_mode)
            self.refresh_data()
            messagebox.showinfo("Importación exitosa", f"Datos cargados correctamente ({len(self.df)} registros). Variables X: {', '.join(selected_x)} Y: {selected_y}")

        btn_frame = ttk.Frame(content_frame)
        btn_frame.grid(row=3, column=0, columnspan=2, pady=10)
        ttk.Button(btn_frame, text="Cancelar", command=dialog.destroy).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Aplicar", command=apply_config).pack(side=tk.LEFT, padx=5)

    def adapt_imported_data(self, new_df):
        required_cols = self.x_cols + [self.y_col]
        num_required = len(required_cols)
        num_available = len(new_df.columns)
        if num_available < num_required:
            messagebox.showerror("Error", f"El archivo debe tener al menos {num_required} columnas (requeridas: {', '.join(required_cols)})")
            return

        dialog = tk.Toplevel(self.root)
        dialog.title("Mapear columnas del CSV")
        dialog.transient(self.root)
        dialog.grab_set()
        content_frame = ttk.Frame(dialog, padding=10)
        content_frame.pack(fill=tk.BOTH, expand=True)
        ttk.Label(content_frame, text="Mapear columnas del CSV a las variables actuales").grid(row=0, column=0, columnspan=2, pady=5)

        mappings = {}
        for i, req_col in enumerate(required_cols):
            ttk.Label(content_frame, text=f"{req_col}:").grid(row=i+1, column=0, sticky='w', pady=3)
            var = tk.StringVar(value=new_df.columns[min(i, len(new_df.columns)-1)])
            combo = ttk.Combobox(content_frame, textvariable=var, values=list(new_df.columns), state='readonly')
            combo.grid(row=i+1, column=1, pady=3, padx=5)
            mappings[req_col] = var

        def apply_mapping():
            selected_cols = [mappings[c].get() for c in required_cols]
            if len(selected_cols) != len(set(selected_cols)):
                messagebox.showwarning("Advertencia", "No puede mapear dos variables a la misma columna")
                return
            new_data = {}
            for req_col in required_cols:
                csv_col = mappings[req_col].get()
                new_data[req_col] = pd.to_numeric(new_df[csv_col], errors='coerce')
            self.df = pd.DataFrame(new_data)
            dialog.destroy()
            self.refresh_data()
            messagebox.showinfo("Importación exitosa", f"Datos cargados correctamente ({len(self.df)} registros importados)")

        btn_frame = ttk.Frame(content_frame)
        btn_frame.grid(row=len(required_cols)+1, column=0, columnspan=2, pady=10)
        ttk.Button(btn_frame, text="Cancelar", command=dialog.destroy).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Aplicar", command=apply_mapping).pack(side=tk.LEFT, padx=5)

    # ---------- Exportar CSV ----------
    def export_csv(self):
        file_path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV files", "*.csv"), ("Todos", "*.*")])
        if not file_path:
            return
        try:
            # exporta el dataframe actual
            self.df.to_csv(file_path, index=False, float_format="%.8g")
            messagebox.showinfo("Exportación", "CSV guardado correctamente.")
        except Exception as e:
            messagebox.showerror("Error de exportación", f"No se pudo guardar el archivo:\n{e}")

    def export_results(self):
        file_path = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Text", "*.txt"), ("Todos", "*.*")])
        if not file_path:
            return
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write("=== ESTADÍSTICAS DESCRIPTIVAS ===\n")
                for item in self.stats_table.get_children():
                    f.write(str(self.stats_table.item(item)['values']) + "\n")
                f.write("\n=== RESULTADOS DE REGRESIÓN ===\n")
                f.write(self.results_text.get(1.0, tk.END))
                # historial de predicciones
                if self.prediction_history:
                    f.write("\n=== PREDICCIONES REALIZADAS ===\n")
                    for p in self.prediction_history:
                        f.write(str(p) + "\n")
            messagebox.showinfo("Exportación", "Resultados guardados correctamente.")
        except Exception as e:
            messagebox.showerror("Error de exportación", f"No se pudo guardar resultados:\n{e}")

    # ---------- Utils ----------
    def toggle_theme(self, theme_name):
        self.current_theme = theme_name
        self.root.configure(bg=self.themes[self.current_theme]['bg'])
        self.update_styles()
        if self.table:
            self.apply_table_theme()
        if self.model is not None:
            self.update_graphs()

    def apply_table_theme(self):
        if self.table:
            try:
                theme = self.themes[self.current_theme]
                config.apply_options({
                    'cellbackgr': theme['table_bg'],
                    'textcolor': theme['fg'],
                    'grid_color': theme['grid'],
                    'font': ('Segoe UI', self.scale(10))
                }, self.table)
                self.table.redraw()
            except Exception as e:
                print("Error applying table theme:", e)

    def reset_analysis(self):
        self.df = pd.DataFrame()
        self.x_cols = []
        self.y_col = 'Y'
        self.model = None
        self.prediction_history = []
        self.create_welcome_screen()

    def show_quick_guide(self):        
        guide = """Guía Rápida:
1. Seleccione Regresión Simple o Múltiple.
2. Ingrese datos manualmente o importe CSV.
3. Configure columnas al importar.
4. Calcule Regresión y revise resultados.
5. Use 'Predecir' para ingresar X y obtener Y (modelo ya calculado).
6. Exporte CSV o resultados cuando necesite."""
        messagebox.showinfo("Guía Rápida", guide)

    def load_quick_example(self):
        try:
            if self.current_mode == 'simple':
                example_data = {'X': [1,2,3,4,5,6,7,8,9,10], 'Y':[2.1,3.9,6.2,8.1,9.8,12.3,14.1,16.2,18.1,20.0]}
            else:
                example_data = {'X1':[1,2,3,4,5,6,7,8,9,10], 'X2':[5,4,3,2,1,5,4,3,2,1], 'Y':[3.2,4.8,6.5,7.8,9.1,10.5,12.1,13.8,15.2,16.9]}
                self.x_cols = ['X1','X2']
            self.df = pd.DataFrame(example_data)
            self.refresh_data()
            messagebox.showinfo("Ejemplo", "Datos de ejemplo cargados.")
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo cargar ejemplo: {e}")

    def clear_widgets(self):
        widgets_to_destroy = [self.table, self.notebook, self.graph_canvas]
        for widget in widgets_to_destroy:
            if widget:
                try:
                    widget.destroy()
                except:
                    pass
        self.table = None
        self.notebook = None
        self.graph_canvas = None
        for widget in self.root.winfo_children():
            if not isinstance(widget, tk.Menu):
                try:
                    widget.destroy()
                except:
                    pass

# ---------- main ----------
if __name__ == "__main__":
    root = tk.Tk()
    app = RegressionAnalyzerPro(root)
    root.mainloop()