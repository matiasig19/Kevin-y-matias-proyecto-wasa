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
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


class RegressionAnalyzerPro:
    """Analizador de regresión mejorado con importación inteligente de CSV y gráficos profesionales."""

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

        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")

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
                'bg': '#F8F9FA', 'fg': '#212529', 'primary': '#4A90E2',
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
        file_menu.add_command(label="Importar CSV Inteligente", command=self.smart_import_csv)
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

        header = ttk.Label(main_frame, text="📈 Regression Analyzer Pro", 
                           font=('Segoe UI', self.scale(24), 'bold'),
                           foreground=self.themes[self.current_theme]['primary'])
        header.pack(pady=self.scale(30))

        subtitle = ttk.Label(main_frame, 
                            text="Importación inteligente de CSV • Análisis automático • Gráficos profesionales",
                            font=('Segoe UI', self.scale(11)))
        subtitle.pack(pady=self.scale(10))

        card_frame = ttk.Frame(main_frame)
        card_frame.pack(expand=True, fill=tk.BOTH, pady=self.scale(20))
        
        self.create_selection_card(card_frame, "📉 Regresión Simple", 
                                   "Análisis con una variable independiente", 'simple', 0)
        self.create_selection_card(card_frame, "📊 Regresión Múltiple", 
                                   "Análisis con múltiples variables independientes", 'multi', 1)
        
        card_frame.columnconfigure(0, weight=1)
        card_frame.columnconfigure(1, weight=1)

        import_frame = ttk.Frame(main_frame)
        import_frame.pack(pady=self.scale(20))
        
        ttk.Button(import_frame, text="🚀 Importar CSV y Auto-configurar", 
                  command=self.smart_import_csv, 
                  style='Primary.TButton').pack(pady=self.scale(10))

    def create_selection_card(self, parent, title, description, mode, column):
        card = ttk.Frame(parent, relief='raised', padding=20)
        
        ttk.Label(card, text=title, 
                 font=('Segoe UI', self.scale(16), 'bold')).pack(pady=self.scale(10))
        
        ttk.Label(card, text=description, 
                 font=('Segoe UI', self.scale(9)),
                 foreground='gray').pack(pady=self.scale(5))
        
        ttk.Button(card, text="Seleccionar", 
                  command=lambda: self.handle_mode_selection(mode), 
                  style='Primary.TButton').pack(fill=tk.X, padx=self.scale(20), 
                                                pady=self.scale(15))
        
        card.grid(row=0, column=column, padx=self.scale(15), sticky='nsew', pady=self.scale(10))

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
        
        content_frame = ttk.Frame(dialog, padding=20)
        content_frame.pack(fill=tk.BOTH, expand=True)
        
        ttk.Label(content_frame, text="Número de variables independientes:", 
                 font=('Segoe UI', self.scale(11))).grid(row=0, column=0, pady=15, sticky='w')
        
        self.num_vars = tk.IntVar(value=2)
        spinbox = ttk.Spinbox(content_frame, from_=1, to=20, textvariable=self.num_vars, width=10)
        spinbox.grid(row=0, column=1, pady=15, padx=15)
        
        btn_frame = ttk.Frame(content_frame)
        btn_frame.grid(row=1, columnspan=2, pady=15)
        
        ttk.Button(btn_frame, text="Cancelar", command=dialog.destroy).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Aceptar", 
                  command=lambda: self.handle_multi_config(dialog), 
                  style='Primary.TButton').pack(side=tk.LEFT, padx=5)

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
        if len(cols) > 0:
            self.df = pd.concat([self.df, pd.DataFrame([[np.nan]*len(cols), 
                                                        [np.nan]*len(cols)], 
                                                       columns=cols)], ignore_index=True)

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
        ttk.Button(parent, text="➕ Agregar Fila", command=self.add_row, 
                  style='Secondary.TButton').pack(side=tk.LEFT, padx=2)
        ttk.Button(parent, text="➖ Eliminar Fila", command=self.remove_row, 
                  style='Secondary.TButton').pack(side=tk.LEFT, padx=2)
        
        if self.current_mode == 'multi':
            ttk.Button(parent, text="📑 Agregar Columna", command=self.add_column, 
                      style='Secondary.TButton').pack(side=tk.LEFT, padx=2)
            ttk.Button(parent, text="🗑 Eliminar Columna", command=self.remove_column, 
                      style='Secondary.TButton').pack(side=tk.LEFT, padx=2)
        
        ttk.Button(parent, text="🚀 Importar CSV", command=self.smart_import_csv, 
                  style='Primary.TButton').pack(side=tk.LEFT, padx=10)
        ttk.Button(parent, text="🔄 Actualizar Datos", command=self.refresh_data, 
                  style='Accent.TButton').pack(side=tk.RIGHT, padx=2)
        ttk.Button(parent, text="🔁 Limpiar NaN", command=self.dropna_prompt, 
                  style='Secondary.TButton').pack(side=tk.RIGHT, padx=2)

    def dropna_prompt(self):
        if messagebox.askyesno("Limpiar datos", "¿Desea eliminar filas con valores faltantes (NaN)?"):
            before = len(self.df)
            self.df = self.df.dropna().reset_index(drop=True)
            after = len(self.df)
            self.refresh_data()
            messagebox.showinfo("Limpieza completada", 
                              f"Se eliminaron {before-after} filas. Datos restantes: {after}")

    def initialize_table(self, parent):
        table_frame = ttk.Frame(parent)
        table_frame.pack(expand=True, fill=tk.BOTH, padx=self.scale(5), pady=self.scale(5))
        
        self.table = Table(table_frame, dataframe=self.df, showtoolbar=True, 
                          showstatusbar=True, editable=True)
        self.table.show()
        self.apply_table_theme()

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
            except Exception:
                pass

    def smart_import_csv(self):
        """Importación inteligente de CSV con detección automática de columnas numéricas."""
        file_path = filedialog.askopenfilename(
            title="Seleccionar archivo CSV", 
            filetypes=[("CSV files", "*.csv"), ("Excel files", "*.xlsx;*.xls"), ("Todos", "*.*")]
        )
        if not file_path:
            return

        try:
            new_df = self.read_csv_smart(file_path)
            
            if new_df is None or new_df.empty:
                raise ValueError("No se pudo leer el archivo o está vacío")

            numeric_cols = self.detect_numeric_columns(new_df)
            
            if len(numeric_cols) < 2:
                messagebox.showerror("Error", 
                    f"El archivo debe tener al menos 2 columnas numéricas (X y Y).\n"
                    f"Columnas numéricas detectadas: {len(numeric_cols)}\n"
                    f"Columnas en el archivo: {list(new_df.columns)}")
                return

            self.show_smart_column_selector(new_df, numeric_cols)

        except Exception as e:
            messagebox.showerror("Error de importación", 
                               f"No se pudo cargar el archivo:\n{str(e)}")

    def read_csv_smart(self, file_path):
        """Lee CSV con múltiples intentos de encoding y delimitadores."""
        encodings = ['utf-8', 'latin1', 'cp1252', 'iso-8859-1']
        delimiters = [',', ';', '\t', '|']
        
        if file_path.endswith('.xlsx') or file_path.endswith('.xls'):
            try:
                return pd.read_excel(file_path)
            except Exception as e:
                print(f"Error leyendo Excel: {e}")
        
        for encoding in encodings:
            for delimiter in delimiters:
                try:
                    df = pd.read_csv(file_path, encoding=encoding, sep=delimiter)
                    if len(df.columns) > 1 and len(df) > 0:
                        return df
                except Exception:
                    continue
            
            try:
                df = pd.read_csv(file_path, encoding=encoding, sep=None, engine='python')
                if len(df.columns) > 1 and len(df) > 0:
                    return df
            except Exception:
                continue
        
        return None

    def detect_numeric_columns(self, df):
        """Detecta columnas que son numéricas o pueden convertirse a numéricas."""
        numeric_cols = []
        
        for col in df.columns:
            try:
                numeric_values = pd.to_numeric(df[col], errors='coerce')
                valid_ratio = numeric_values.notna().sum() / len(df)
                
                if valid_ratio >= 0.7:
                    numeric_cols.append(col)
            except Exception:
                continue
        
        return numeric_cols

    def show_smart_column_selector(self, new_df, numeric_cols):
        """Muestra un diálogo inteligente para seleccionar columnas."""
        dialog = tk.Toplevel(self.root)
        dialog.title("🚀 Configuración Inteligente de Análisis")
        dialog.geometry("650x550")
        dialog.transient(self.root)
        dialog.grab_set()
        
        main_frame = ttk.Frame(dialog, padding=20)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        info_frame = ttk.LabelFrame(main_frame, text="📊 Información del Archivo", padding=10)
        info_frame.pack(fill=tk.X, pady=10)
        
        ttk.Label(info_frame, text=f"Total de filas: {len(new_df)}", 
                 font=('Segoe UI', 10, 'bold')).pack(anchor='w')
        ttk.Label(info_frame, text=f"Total de columnas: {len(new_df.columns)}", 
                 font=('Segoe UI', 10)).pack(anchor='w')
        ttk.Label(info_frame, text=f"Columnas numéricas: {len(numeric_cols)}", 
                 font=('Segoe UI', 10)).pack(anchor='w')
        
        y_frame = ttk.LabelFrame(main_frame, text="🎯 Variable Dependiente (Y)", padding=10)
        y_frame.pack(fill=tk.X, pady=10)
        
        ttk.Label(y_frame, text="Seleccione la variable a predecir:").pack(anchor='w', pady=5)
        y_var = tk.StringVar(value=numeric_cols[-1] if numeric_cols else "")
        y_combo = ttk.Combobox(y_frame, textvariable=y_var, values=numeric_cols, 
                              state='readonly', width=50)
        y_combo.pack(fill=tk.X, pady=5)
        
        x_frame = ttk.LabelFrame(main_frame, text="📈 Variables Independientes (X)", padding=10)
        x_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        
        ttk.Label(x_frame, text="Seleccione las variables predictoras (mínimo 1):").pack(anchor='w', pady=5)
        
        canvas = tk.Canvas(x_frame, height=150)
        scrollbar = ttk.Scrollbar(x_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        x_vars = {}
        for col in numeric_cols:
            if col != y_var.get():
                var = tk.BooleanVar(value=True)
                cb = ttk.Checkbutton(scrollable_frame, text=col, variable=var)
                cb.pack(anchor='w', padx=5, pady=2)
                x_vars[col] = var
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        btn_frame = ttk.Frame(main_frame)
        btn_frame.pack(fill=tk.X, pady=15)
        
        def apply_selection():
            selected_y = y_var.get()
            if not selected_y:
                messagebox.showwarning("Advertencia", "Debe seleccionar una variable dependiente (Y)")
                return
                
            selected_x = [col for col, var in x_vars.items() 
                         if var.get() and col != selected_y]
            
            if not selected_x:
                messagebox.showwarning("Advertencia", 
                    "Debe seleccionar al menos una variable independiente (X)")
                return
            
            self.y_col = 'Y'
            self.x_cols = [f'X{i+1}' for i in range(len(selected_x))]
            
            new_data = {}
            for i, col in enumerate(selected_x):
                new_data[self.x_cols[i]] = pd.to_numeric(new_df[col], errors='coerce')
            new_data[self.y_col] = pd.to_numeric(new_df[selected_y], errors='coerce')
            
            self.df = pd.DataFrame(new_data)
            self.df = self.df.dropna(thresh=len(self.df.columns) * 0.5).reset_index(drop=True)
            
            self.current_mode = 'simple' if len(self.x_cols) == 1 else 'multi'
            
            dialog.destroy()
            self.setup_workspace(self.current_mode)
            self.refresh_data()
            
            messagebox.showinfo("✅ Importación exitosa", 
                f"Datos cargados correctamente!\n\n"
                f"📊 Registros: {len(self.df)}\n"
                f"📈 Variables X: {', '.join(selected_x)}\n"
                f"🎯 Variable Y: {selected_y}")
        
        ttk.Button(btn_frame, text="Cancelar", command=dialog.destroy).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="✓ Aplicar Configuración", 
                  command=apply_selection, 
                  style='Primary.TButton').pack(side=tk.RIGHT, padx=5)

    def create_results_tab(self):
        results_tab = ttk.Frame(self.notebook)
        self.notebook.add(results_tab, text="📊 Resultados")
        
        main_frame = ttk.Frame(results_tab)
        main_frame.pack(expand=True, fill=tk.BOTH)
        
        stats_frame = ttk.LabelFrame(main_frame, text="📈 Estadísticas Descriptivas", padding=10)
        stats_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.stats_table = ttk.Treeview(stats_frame, 
            columns=('Variable', 'Media', 'Mediana', 'Desv', 'IQR', 'Min', 'Max'),
            show='headings', height=5)
        
        for col in self.stats_table['columns']:
            self.stats_table.heading(col, text=col)
            self.stats_table.column(col, width=100)
        
        scrollbar = ttk.Scrollbar(stats_frame, orient="vertical", command=self.stats_table.yview)
        self.stats_table.configure(yscrollcommand=scrollbar.set)
        
        self.stats_table.pack(side=tk.LEFT, expand=True, fill=tk.BOTH)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        reg_frame = ttk.LabelFrame(main_frame, text="📉 Resultados de Regresión", padding=10)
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
        
        ttk.Label(control_frame, text="Variable:", font=('Segoe UI', 10, 'bold')).pack(side=tk.LEFT, padx=5)
        self.var_selector = ttk.Combobox(control_frame, state='readonly', width=20)
        self.var_selector.pack(side=tk.LEFT, padx=5)
        self.var_selector.bind('<<ComboboxSelected>>', self.update_distribution_plots)
        
        ttk.Label(control_frame, text="Bins:", font=('Segoe UI', 10)).pack(side=tk.LEFT, padx=15)
        self.bins_slider = ttk.Scale(control_frame, from_=5, to=50, orient=tk.HORIZONTAL)
        self.bins_slider.set(self.bins)
        self.bins_slider.pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)
        
        self.bins_label = ttk.Label(control_frame, text=f"{self.bins}", font=('Segoe UI', 10, 'bold'))
        self.bins_label.pack(side=tk.LEFT, padx=5)
        
        try:
            self.bins_slider.configure(command=lambda e: self.on_bins_change())
        except Exception:
            pass
        
        graph_frame = ttk.Frame(main_frame)
        graph_frame.pack(expand=True, fill=tk.BOTH, pady=10)
        
        self.dist_fig = Figure(figsize=(10, 5), facecolor='white')
        self.dist_ax = self.dist_fig.add_subplot(111)
        self.dist_canvas = FigureCanvasTkAgg(self.dist_fig, graph_frame)
        self.dist_canvas.get_tk_widget().pack(expand=True, fill=tk.BOTH)
        
        table_frame = ttk.Frame(main_frame)
        table_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        self.freq_table = ttk.Treeview(table_frame, 
            columns=('Intervalo', 'Frecuencia', 'Frec. Relativa', 'Porcentaje'),
            show='headings', height=6)
        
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
        
        counts, bins, patches = self.dist_ax.hist(data, bins=self.bins, 
            alpha=0.75, color='#3498db', edgecolor='#2c3e50', linewidth=1.5)
        
        cm = plt.cm.viridis
        norm = plt.Normalize(vmin=counts.min(), vmax=counts.max())
        for count, patch in zip(counts, patches):
            patch.set_facecolor(cm(norm(count)))
        
        bin_centers = 0.5 * (bins[:-1] + bins[1:])
        self.dist_ax.plot(bin_centers, counts, marker='o', linestyle='-', 
                         color='#e74c3c', linewidth=2.5, markersize=8, 
                         label='Polígono de frecuencia', alpha=0.8)
        
        self.dist_ax.set_xlabel(selected_var, fontsize=12, fontweight='bold')
        self.dist_ax.set_ylabel('Frecuencia', fontsize=12, fontweight='bold')
        self.dist_ax.set_title(f'Distribución de {selected_var}', fontsize=14, fontweight='bold', pad=20)
        self.dist_ax.legend(loc='upper right', fontsize=10)
        self.dist_ax.grid(True, alpha=0.3, linestyle='--')
        
        self.dist_fig.tight_layout()
        self.dist_canvas.draw()
        self.update_frequency_table(data, bins, counts)

    def update_frequency_table(self, data, bins, counts):
        for item in self.freq_table.get_children():
            self.freq_table.delete(item)
        
        total = sum(counts) if len(counts) else 1
        for i in range(len(counts)):
            interval = f"{bins[i]:.4f} - {bins[i+1]:.4f}"
            freq_rel = counts[i]/total
            percentage = f"{freq_rel*100:.2f}%"
            self.freq_table.insert('', 'end', 
                values=(interval, int(counts[i]), f"{freq_rel:.4f}", percentage))

    def create_graphs_tab(self):
        graphs_tab = ttk.Frame(self.notebook)
        self.notebook.add(graphs_tab, text="📈 Gráficos")
        
        bottom_bar = ttk.Frame(self.root)
        bottom_bar.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Button(bottom_bar, text="📉 Calcular Estadísticas", 
                  command=self.calculate_descriptive_stats, 
                  style='Secondary.TButton').pack(side=tk.RIGHT, padx=3)
        ttk.Button(bottom_bar, text="💾 Exportar Resultados", 
                  command=self.export_results, 
                  style='Secondary.TButton').pack(side=tk.RIGHT, padx=3)
        ttk.Button(bottom_bar, text="🔮 Predecir", 
                  command=self.open_prediction_dialog, 
                  style='Secondary.TButton').pack(side=tk.RIGHT, padx=3)
        ttk.Button(bottom_bar, text="⚙ Calcular Regresión", 
                  command=self.calculate_regression, 
                  style='Accent.TButton').pack(side=tk.RIGHT, padx=3)

    def open_prediction_dialog(self):
        if self.model is None:
            messagebox.showwarning("Sin modelo", 
                "Primero calcule la regresión para usar el predictor.")
            return

        dialog = tk.Toplevel(self.root)
        dialog.title("🔮 Predictor — Ingrese valores de X")
        dialog.transient(self.root)
        dialog.grab_set()
        
        entries = {}
        frame = ttk.Frame(dialog, padding=20)
        frame.pack(fill=tk.BOTH, expand=True)
        
        ttk.Label(frame, text="Ingrese los valores de las variables:", 
                 font=('Segoe UI', 11, 'bold')).grid(row=0, column=0, columnspan=2, pady=10)

        for i, x in enumerate(self.x_cols):
            ttk.Label(frame, text=f"{x}:", font=('Segoe UI', 10)).grid(
                row=i+1, column=0, sticky='w', padx=5, pady=8)
            var = tk.StringVar(value="")
            e = ttk.Entry(frame, textvariable=var, width=20)
            e.grid(row=i+1, column=1, padx=5, pady=8)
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
                
                messagebox.showinfo("✅ Predicción exitosa", 
                    f"Predicción Y = {yhat:.6f}\n\n"
                    f"Valores ingresados:\n" + 
                    "\n".join([f"{k}: {v}" for k, v in rec.items() if k != 'Y_pred']))
                
                dialog.destroy()
            except Exception as e:
                messagebox.showerror("Error en predicción", str(e))

        btn_frame = ttk.Frame(frame)
        btn_frame.grid(row=len(self.x_cols)+1, column=0, columnspan=2, pady=15)
        
        ttk.Button(btn_frame, text="Cancelar", command=dialog.destroy).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="✓ Predecir", command=do_predict, 
                  style='Primary.TButton').pack(side=tk.LEFT, padx=5)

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
                    stats_data.append((col, f"{mean:.4f}", f"{median:.4f}", 
                                     f"{std:.4f}", f"{iqr:.4f}", 
                                     f"{min_val:.4f}", f"{max_val:.4f}"))

            for item in self.stats_table.get_children():
                self.stats_table.delete(item)
            
            for row in stats_data:
                self.stats_table.insert('', 'end', values=row)

            if hasattr(self, 'var_selector'):
                cols = list(self.df.columns)
                self.var_selector['values'] = cols
                if cols:
                    self.var_selector.current(0)
            
            messagebox.showinfo("✅ Estadísticas calculadas", 
                              "Estadísticas descriptivas calculadas correctamente.")
        except Exception as e:
            messagebox.showerror("Error", f"No se pudieron calcular estadísticas: {e}")

    def calculate_regression(self):
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=ValueWarning)
                self.update_dataframe()
                self.validate_data()
                
                if len(self.df) <= len(self.x_cols) + 1:
                    raise ValueError("No hay suficientes observaciones para el número de variables")

                X = sm.add_constant(self.df[self.x_cols])
                y = self.df[self.y_col]

                with np.errstate(divide='ignore', invalid='ignore'):
                    self.model = sm.OLS(y, X).fit()

                if self.model is None:
                    raise ValueError("No se pudo ajustar el modelo")
                
                self.show_results()
                self.update_graphs()
                self.calculate_descriptive_stats()
                
                messagebox.showinfo("✅ Análisis completado", 
                    f"Regresión calculada exitosamente!\n\n"
                    f"R² = {self.model.rsquared:.4f}\n"
                    f"R² Ajustado = {self.model.rsquared_adj:.4f}")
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
                raise ValueError("Existe multicolinealidad perfecta entre variables")

    def show_results(self):
        if self.results_text is None:
            return
        
        self.results_text.delete(1.0, tk.END)
        report = []
        
        if self.model is None:
            report.append("No hay modelo calculado.")
            self.results_text.insert(tk.END, "\n".join(report))
            return
        
        report.append("="*60)
        report.append("RESULTADOS DEL ANÁLISIS DE REGRESIÓN")
        report.append("="*60)
        report.append(f"\nObservaciones: {int(self.model.nobs)}")
        
        try:
            report.append(f"R² (Coef. Determinación): {self.model.rsquared:.6f}")
            report.append(f"R² Ajustado: {self.model.rsquared_adj:.6f}")
        except:
            report.append("R²: No calculable")
        
        try:
            y = self.model.model.endog
            y_pred = self.model.predict()
            mae = mean_absolute_error(y, y_pred)
            mse = mean_squared_error(y, y_pred)
            rmse = np.sqrt(mse)
            
            report.append(f"\nMétricas de Error:")
            report.append(f"  MAE (Error Absoluto Medio): {mae:.6f}")
            report.append(f"  MSE (Error Cuadrático Medio): {mse:.6f}")
            report.append(f"  RMSE (Raíz del ECM): {rmse:.6f}")
        except:
            pass
        
        try:
            report.append(f"\nCriterios de Información:")
            report.append(f"  AIC: {self.model.aic:.4f}")
            report.append(f"  BIC: {self.model.bic:.4f}")
        except:
            pass

        report.append("\n" + "="*60)
        report.append("COEFICIENTES DE REGRESIÓN")
        report.append("="*60)
        
        params = self.model.params.to_dict()
        for k, v in params.items():
            report.append(f"{k:15s} = {v:12.6f}")

        eq = self.build_equation_string(params)
        report.append("\n" + "="*60)
        report.append("ECUACIÓN DE REGRESIÓN")
        report.append("="*60)
        report.append(eq)
        
        if self.current_mode == 'multi':
            try:
                report.append("\n" + "="*60)
                report.append("VIF (Factor de Inflación de Varianza)")
                report.append("="*60)
                report.append("(VIF > 10 indica multicolinealidad problemática)")
                
                vif_data = {}
                for i, col in enumerate(self.x_cols):
                    vif = variance_inflation_factor(self.df[self.x_cols].values, i)
                    vif_data[col] = float(vif)
                
                for c, val in vif_data.items():
                    status = "⚠️ Alto" if val > 10 else "✓ Aceptable"
                    report.append(f"{c:15s}: {val:8.4f}  {status}")
            except Exception as e:
                report.append(f"\nVIF: no calculable ({e})")

        self.results_text.insert(tk.END, "\n".join(report))

    def build_equation_string(self, params):
        terms = []
        const = params.get('const') or params.get('Intercept') or params.get('Const') or 0.0
        terms.append(f"{const:.6f}")
        
        for x in self.x_cols:
            coef = params.get(x, 0.0)
            if coef >= 0:
                terms.append(f"+ {coef:.6f}*{x}")
            else:
                terms.append(f"- {abs(coef):.6f}*{x}")
        
        eq = "Y = " + " ".join(terms)
        eq = eq.replace("+ -", "- ").replace("- +", "- ")
        return eq

    def update_graphs(self):
        if not hasattr(self, 'notebook') or len(self.notebook.winfo_children()) < 3:
            return
        
        try:
            graphs_tab = self.notebook.winfo_children()[2]
            for w in graphs_tab.winfo_children():
                w.destroy()
        except:
            return

        theme = self.themes[self.current_theme]
        
        try:
            if self.model is None:
                fig = Figure(figsize=(8, 6))
                ax = fig.add_subplot(111)
                ax.text(0.5, 0.5, 'No hay datos para graficar\n\nCalcule la regresión primero', 
                       ha='center', va='center', fontsize=14)
                ax.set_axis_off()
            elif self.current_mode == 'simple':
                fig = self.create_simple_regression_plot(theme)
            else:
                if len(self.x_cols) == 2:
                    fig = self.create_multi_regression_2vars(theme)
                else:
                    fig = self.create_multi_regression_nvars(theme)
        except Exception as e:
            fig = Figure(figsize=(8, 6))
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, f'Error al generar gráficos:\n{e}', 
                   ha='center', va='center', fontsize=12)
            ax.set_axis_off()

        self.display_graph(fig)

    def create_simple_regression_plot(self, theme):
        fig = Figure(figsize=(12, 8), facecolor='white')
        gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)
        
        ax1 = fig.add_subplot(gs[0, :])
        x_data = self.df[self.x_cols[0]].dropna()
        y_data = self.df[self.y_col].dropna()
        
        mask = x_data.index.isin(y_data.index)
        x_clean = x_data[mask]
        y_clean = y_data[x_clean.index]
        
        ax1.scatter(x_clean, y_clean, alpha=0.6, s=80, color='#3498db', 
                   edgecolors='#2c3e50', linewidth=1.5, label='Datos observados')
        
        x_sorted = np.sort(x_clean.values)
        X_sorted = sm.add_constant(pd.DataFrame({self.x_cols[0]: x_sorted}))
        y_pred = self.model.predict(X_sorted)
        
        ax1.plot(x_sorted, y_pred, 'r-', linewidth=3, label='Línea de regresión', alpha=0.8)
        
        params = self.model.params.to_dict()
        eq = self.build_equation_string(params)
        r2 = self.model.rsquared
        
        textstr = f'{eq}\nR² = {r2:.4f}'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax1.text(0.05, 0.95, textstr, transform=ax1.transAxes, fontsize=11,
                verticalalignment='top', bbox=props)
        
        ax1.set_xlabel(self.x_cols[0], fontsize=12, fontweight='bold')
        ax1.set_ylabel(self.y_col, fontsize=12, fontweight='bold')
        ax1.set_title('Regresión Lineal Simple', fontsize=14, fontweight='bold', pad=15)
        ax1.legend(loc='lower right', fontsize=10)
        ax1.grid(True, alpha=0.3, linestyle='--')
        
        ax2 = fig.add_subplot(gs[1, 0])
        residuals = self.model.resid
        ax2.scatter(self.model.fittedvalues, residuals, alpha=0.6, s=60, 
                   color='#e74c3c', edgecolors='#c0392b')
        ax2.axhline(y=0, color='black', linestyle='--', linewidth=2)
        ax2.set_xlabel('Valores ajustados', fontsize=10, fontweight='bold')
        ax2.set_ylabel('Residuos', fontsize=10, fontweight='bold')
        ax2.set_title('Gráfico de Residuos', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        ax3 = fig.add_subplot(gs[1, 1])
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=ax3)
        ax3.set_title('Q-Q Plot (Normalidad)', fontsize=12, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        
        fig.tight_layout()
        return fig

    def create_multi_regression_2vars(self, theme):
        fig = Figure(figsize=(14, 10), facecolor='white')
        gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)
        
        ax1 = fig.add_subplot(gs[0, 0])
        corr_matrix = self.df.corr()
        sns.heatmap(corr_matrix, annot=True, fmt=".3f", cmap='RdYlGn', 
                   ax=ax1, linewidths=2, cbar_kws={'label': 'Correlación'},
                   vmin=-1, vmax=1, center=0)
        ax1.set_title('Matriz de Correlación', fontsize=12, fontweight='bold')
        
        ax2 = fig.add_subplot(gs[0, 1], projection='3d')
        x1 = self.df[self.x_cols[0]].dropna()
        x2 = self.df[self.x_cols[1]].dropna()
        y = self.df[self.y_col].dropna()
        
        common_idx = x1.index.intersection(x2.index).intersection(y.index)
        x1_clean = x1[common_idx]
        x2_clean = x2[common_idx]
        y_clean = y[common_idx]
        
        ax2.scatter(x1_clean, x2_clean, y_clean, c='#3498db', marker='o', 
                   s=60, alpha=0.6, edgecolors='#2c3e50')
        
        x1_range = np.linspace(x1_clean.min(), x1_clean.max(), 20)
        x2_range = np.linspace(x2_clean.min(), x2_clean.max(), 20)
        x1_grid, x2_grid = np.meshgrid(x1_range, x2_range)
        
        X_pred = pd.DataFrame({
            self.x_cols[0]: x1_grid.ravel(),
            self.x_cols[1]: x2_grid.ravel()
        })
        X_pred = sm.add_constant(X_pred)
        y_pred = self.model.predict(X_pred).values.reshape(x1_grid.shape)
        
        surf = ax2.plot_surface(x1_grid, x2_grid, y_pred, alpha=0.5, 
                               cmap='viridis', edgecolor='none')
        
        ax2.set_xlabel(self.x_cols[0], fontsize=10, fontweight='bold')
        ax2.set_ylabel(self.x_cols[1], fontsize=10, fontweight='bold')
        ax2.set_zlabel(self.y_col, fontsize=10, fontweight='bold')
        ax2.set_title('Regresión Múltiple 3D', fontsize=12, fontweight='bold')
        
        for idx in range(2):
            ax = fig.add_subplot(gs[1, idx])
            self.create_partial_regression_plot(ax, theme, var_index=idx)
        
        fig.tight_layout()
        return fig

    def create_multi_regression_nvars(self, theme):
        n_vars = len(self.x_cols)
        fig = Figure(figsize=(14, 10), facecolor='white')
        
        if n_vars <= 4:
            gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)
            
            ax1 = fig.add_subplot(gs[0, :])
            corr_matrix = self.df.corr()
            sns.heatmap(corr_matrix, annot=True, fmt=".3f", cmap='RdYlGn',
                       ax=ax1, linewidths=2, vmin=-1, vmax=1, center=0)
            ax1.set_title('Matriz de Correlación', fontsize=12, fontweight='bold')
            
            for i in range(min(2, n_vars)):
                ax = fig.add_subplot(gs[1, i])
                self.create_partial_regression_plot(ax, theme, var_index=i)
        else:
            gs = GridSpec(3, 2, figure=fig, hspace=0.4, wspace=0.3)
            
            ax1 = fig.add_subplot(gs[0, :])
            corr_matrix = self.df.corr()
            sns.heatmap(corr_matrix, annot=True, fmt=".3f", cmap='RdYlGn',
                       ax=ax1, linewidths=1.5, vmin=-1, vmax=1, center=0)
            ax1.set_title('Matriz de Correlación', fontsize=12, fontweight='bold')
            
            for i in range(min(4, n_vars)):
                row = 1 + i // 2
                col = i % 2
                ax = fig.add_subplot(gs[row, col])
                self.create_partial_regression_plot(ax, theme, var_index=i)
        
        fig.tight_layout()
        return fig

    def create_partial_regression_plot(self, ax, theme, var_index):
        if var_index >= len(self.x_cols):
            ax.axis('off')
            return
        
        x_var = self.x_cols[var_index]
        x_data = self.df[x_var].dropna()
        y_data = self.df[self.y_col].dropna()
        
        common_idx = x_data.index.intersection(y_data.index)
        x_data = x_data[common_idx]
        y_data = y_data[common_idx]
        
        other = [c for c in self.x_cols if c != x_var]
        
        if other:
            try:
                y_resid = sm.OLS(y_data, sm.add_constant(
                    self.df[other].loc[common_idx])).fit().resid
                x_resid = sm.OLS(x_data, sm.add_constant(
                    self.df[other].loc[common_idx])).fit().resid
            except:
                y_resid = y_data - np.mean(y_data)
                x_resid = x_data - np.mean(x_data)
        else:
            y_resid = y_data - np.mean(y_data)
            x_resid = x_data - np.mean(x_data)
        
        ax.scatter(x_resid, y_resid, alpha=0.6, s=60, color='#3498db',
                  edgecolors='#2c3e50')
        
        try:
            partial_model = sm.OLS(y_resid, sm.add_constant(x_resid)).fit()
            x_sorted = np.sort(x_resid)
            Xs = sm.add_constant(pd.DataFrame({x_var: x_sorted}))
            ax.plot(x_sorted, partial_model.predict(Xs), 'r-', linewidth=2.5)
        except:
            pass
        
        ax.set_xlabel(f'Residuos de {x_var}', fontsize=9, fontweight='bold')
        ax.set_ylabel(f'Residuos de {self.y_col}', fontsize=9, fontweight='bold')
        ax.set_title(f'Regresión Parcial: {x_var}', fontsize=10, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')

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
        except Exception:
            pass

    def export_csv(self):
        file_path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("Todos", "*.*")])
        
        if not file_path:
            return
        
        try:
            self.df.to_csv(file_path, index=False, float_format="%.8g")
            messagebox.showinfo("✅ Exportación exitosa", 
                              f"CSV guardado correctamente en:\n{file_path}")
        except Exception as e:
            messagebox.showerror("Error de exportación", 
                               f"No se pudo guardar el archivo:\n{e}")

    def export_results(self):
        file_path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("Todos", "*.*")])
        
        if not file_path:
            return
        
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write("="*70 + "\n")
                f.write("REPORTE COMPLETO DE ANÁLISIS DE REGRESIÓN\n")
                f.write("="*70 + "\n\n")
                
                f.write("ESTADÍSTICAS DESCRIPTIVAS\n")
                f.write("-"*70 + "\n")
                for item in self.stats_table.get_children():
                    vals = self.stats_table.item(item)['values']
                    f.write(f"{vals}\n")
                
                f.write("\n" + "="*70 + "\n")
                f.write("RESULTADOS DE REGRESIÓN\n")
                f.write("="*70 + "\n")
                f.write(self.results_text.get(1.0, tk.END))
                
                if self.prediction_history:
                    f.write("\n" + "="*70 + "\n")
                    f.write("HISTORIAL DE PREDICCIONES\n")
                    f.write("="*70 + "\n")
                    for i, p in enumerate(self.prediction_history, 1):
                        f.write(f"\nPredicción #{i}:\n")
                        for key, val in p.items():
                            f.write(f"  {key}: {val}\n")
            
            messagebox.showinfo("✅ Exportación exitosa", 
                              f"Resultados guardados correctamente en:\n{file_path}")
        except Exception as e:
            messagebox.showerror("Error de exportación", 
                               f"No se pudo guardar resultados:\n{e}")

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
        guide = """
╔══════════════════════════════════════════════════════════════╗
║            GUÍA RÁPIDA - REGRESSION ANALYZER PRO             ║
╚══════════════════════════════════════════════════════════════╝

🚀 IMPORTACIÓN INTELIGENTE DE CSV:
   • El programa detecta automáticamente columnas numéricas
   • Soporta múltiples formatos: CSV, Excel (.xlsx, .xls)
   • Detecta automáticamente delimitadores (coma, punto y coma, tab)
   • Maneja múltiples codificaciones (UTF-8, Latin1, etc.)

📊 PASOS PARA EL ANÁLISIS:

1️⃣ Importar Datos:
   - Haga clic en "Importar CSV Inteligente"
   - Seleccione su archivo
   - El programa mostrará las columnas numéricas detectadas
   - Seleccione la variable Y (dependiente)
   - Seleccione las variables X (independientes)

2️⃣ Configurar Análisis:
   - Regresión Simple: 1 variable independiente
   - Regresión Múltiple: 2 o más variables independientes

3️⃣ Calcular Estadísticas:
   - Haga clic en "Calcular Estadísticas"
   - Revise las estadísticas descriptivas

4️⃣ Ejecutar Regresión:
   - Haga clic en "Calcular Regresión"
   - Revise R², coeficientes y métricas de error

5️⃣ Interpretar Resultados:
   - Pestaña "Resultados": Coeficientes y estadísticas
   - Pestaña "Gráficos": Visualizaciones
   - Pestaña "Distribución": Histogramas y frecuencias

6️⃣ Realizar Predicciones:
   - Haga clic en "Predecir"
   - Ingrese valores de X
   - Obtenga el valor predicho de Y

💾 EXPORTACIÓN:
   - Exportar CSV: Guarda los datos actuales
   - Exportar Resultados: Guarda análisis completo en TXT

🎨 PERSONALIZACIÓN:
   - Menú "Tema": Cambiar entre claro y oscuro
   - Los gráficos se adaptan al tema seleccionado

⚠️ REQUISITOS DE DATOS:
   - Mínimo 2 columnas numéricas
   - Al menos 70% de valores válidos por columna
   - Datos sin multicolinealidad perfecta

📈 INTERPRETACIÓN:
   - R² cercano a 1: Buen ajuste
   - VIF > 10: Multicolinealidad problemática
   - Residuos aleatorios: Modelo adecuado
        """
        
        dialog = tk.Toplevel(self.root)
        dialog.title("📚 Guía Rápida")
        dialog.geometry("700x600")
        dialog.transient(self.root)
        
        text_widget = tk.Text(dialog, wrap=tk.WORD, font=('Consolas', 10))
        scrollbar = ttk.Scrollbar(dialog, command=text_widget.yview)
        text_widget.config(yscrollcommand=scrollbar.set)
        
        text_widget.pack(side=tk.LEFT, expand=True, fill=tk.BOTH, padx=10, pady=10)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y, pady=10)
        
        text_widget.insert(1.0, guide)
        text_widget.config(state=tk.DISABLED)

    def load_quick_example(self):
        try:
            if self.current_mode == 'simple' or self.current_mode is None:
                example_data = {
                    'X': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
                    'Y': [2.3, 4.1, 6.5, 8.2, 10.1, 12.4, 14.3, 16.5, 18.2, 20.5,
                          22.1, 24.3, 26.2, 28.4, 30.1]
                }
                self.x_cols = ['X']
                self.current_mode = 'simple'
            else:
                example_data = {
                    'X1': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
                    'X2': [5, 4, 6, 3, 7, 2, 8, 1, 9, 5, 4, 6, 3, 7, 2],
                    'Y': [3.5, 5.2, 7.8, 8.1, 11.3, 10.2, 15.1, 13.5, 18.9,
                          16.2, 14.8, 19.5, 17.3, 23.1, 19.8]
                }
                self.x_cols = ['X1', 'X2']
            
            self.df = pd.DataFrame(example_data)
            
            if self.current_mode is None:
                self.current_mode = 'simple'
                self.setup_workspace(self.current_mode)
            else:
                self.refresh_data()
            
            messagebox.showinfo("✅ Ejemplo cargado", 
                f"Datos de ejemplo cargados correctamente.\n\n"
                f"Tipo: Regresión {self.current_mode}\n"
                f"Filas: {len(self.df)}\n"
                f"Variables: {', '.join(self.x_cols)} → Y")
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


# ==================== MAIN ====================
if __name__ == "__main__":
    try:
        from scipy import stats
    except Exception:
        pass
    
    root = tk.Tk()
    app = RegressionAnalyzerPro(root)
    root.mainloop()