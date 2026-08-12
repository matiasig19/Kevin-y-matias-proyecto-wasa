import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec

from pandastable import Table, TableModel, config
import statsmodels.api as sm

from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.sm_exceptions import ValueWarning
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
from mpl_toolkits.mplot3d import Axes3D

class RegressionAnalyzerPro:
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
        self.residual_plots = []
        self.current_theme = 'light'
        self.bins = 10
        
        self.setup_scaling()
        self.initialize_theme()
        self.setup_main_window()
        self.setup_styles()
        self.setup_menu()
        self.create_welcome_screen()

    def setup_scaling(self):
        self.base_width = 1366
        self.base_height = 768
        self.scale_factor = min(
            self.root.winfo_screenwidth()/self.base_width,
            self.root.winfo_screenheight()/self.base_height
        )
        self.root.tk.call('tk', 'scaling', self.scale_factor * 1.5)

    def scale(self, size):
        return int(size * self.scale_factor)

    def initialize_theme(self):
        self.themes = {
            'light': {
                'bg': '#F8F9FA', 'fg': '#212529', 'primary': '#4A90E2',
                'secondary': '#50E3C2', 'accent': '#FF6B6B',
                'table_bg': '#FFFFFF', 'grid': '#DEE2E6',
                'plot_bg': '#FFFFFF', 'text': '#212529'
            },
            'dark': {
                'bg': '#1A1A1A', 'fg': '#E9ECEF', 'primary': '#6C757D',
                'secondary': '#20C997', 'accent': '#FF8787',
                'table_bg': '#2D2D2D', 'grid': '#495057',
                'plot_bg': '#2D2D2D', 'text': '#E9ECEF'
            }
        }

    def setup_main_window(self):
        self.root.title("Advanced Regression Analyzer Pro")
        self.root.geometry(f"{self.scale(1366)}x{self.scale(768)}")
        self.root.minsize(self.scale(1024), self.scale(600))
        self.root.configure(bg=self.themes[self.current_theme]['bg'])
        self.root.state('zoomed')

    def setup_styles(self):
        self.style = ttk.Style()
        self.style.theme_use('clam')
        self.update_styles()

    def update_styles(self):
        theme = self.themes[self.current_theme]
        self.style.configure('.', 
            background=theme['bg'], foreground=theme['fg'],
            font=('Segoe UI', self.scale(10)))
        self.style.configure('TFrame', background=theme['bg'])
        self.style.configure('TLabel', background=theme['bg'], foreground=theme['fg'])
        self.style.configure('TButton', padding=self.scale(8), relief='flat')
        self.style.configure('TNotebook', background=theme['bg'], borderwidth=0)
        self.style.configure('TNotebook.Tab', 
            background=theme['secondary'], foreground=theme['fg'],
            padding=[self.scale(15), self.scale(5)],
            font=('Segoe UI', self.scale(10), 'bold'))
        self.style.map('TNotebook.Tab',
            background=[('selected', theme['primary'])],
            foreground=[('selected', 'white')])
        self.style.configure('Primary.TButton', background=theme['primary'], foreground='white')
        self.style.configure('Secondary.TButton', background=theme['secondary'], foreground='white')
        self.style.configure('Accent.TButton', background=theme['accent'], foreground='white')
        self.style.configure('TCombobox', fieldbackground=theme['table_bg'], background=theme['table_bg'])
        self.style.configure('Horizontal.TScale', background=theme['bg'])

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
        main_frame.pack(expand=True, fill=tk.BOTH, padx=self.scale(50), pady=self.scale(50))
        
        header = ttk.Label(main_frame, 
                         text="📈 Regression Analyzer Pro", 
                         font=('Segoe UI', self.scale(24), 'bold'),
                         foreground=self.themes[self.current_theme]['primary'])
        header.pack(pady=self.scale(40))
        
        card_frame = ttk.Frame(main_frame)
        card_frame.pack(expand=True)
        
        self.create_selection_card(card_frame, "📉 Regresión Simple", 'simple', 0)
        self.create_selection_card(card_frame, "📊 Regresión Múltiple", 'multi', 1)
        
        card_frame.columnconfigure(0, weight=1)
        card_frame.columnconfigure(1, weight=1)
        self.style.configure('Card.TFrame', 
                           background=self.themes[self.current_theme]['table_bg'],
                           relief='raised', borderwidth=2)

    def create_selection_card(self, parent, text, mode, column):
        card = ttk.Frame(parent, style='Card.TFrame')
        ttk.Label(card, text=text, 
                 font=('Segoe UI', self.scale(14), 'bold')).pack(pady=self.scale(15), padx=self.scale(30))
        ttk.Button(card, text="Seleccionar", 
                  command=lambda: self.handle_mode_selection(mode),
                  style='Primary.TButton').pack(pady=self.scale(15), fill=tk.X, padx=self.scale(20))
        card.grid(row=0, column=column, padx=self.scale(20), sticky='nsew')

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
        spinbox = ttk.Spinbox(content_frame, from_=1, to=10, 
                             textvariable=self.num_vars, width=5)
        spinbox.grid(row=0, column=1, pady=10, padx=10)
        
        btn_frame = ttk.Frame(content_frame)
        btn_frame.grid(row=1, columnspan=2, pady=10)
        
        ttk.Button(btn_frame, text="Cancelar", command=dialog.destroy).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Aceptar", command=lambda: self.handle_multi_config(dialog)).pack(side=tk.LEFT, padx=5)

    def handle_multi_config(self, dialog):
        try:
            num_vars = self.num_vars.get()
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
        self.df.loc[0] = [np.nan]*len(cols)
        self.df.loc[1] = [np.nan]*len(cols)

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
        self.notebook.pack(expand=True, fill=tk.BOTH, padx=self.scale(10), pady=self.scale(10))
        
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
        ttk.Button(parent, text="➕ Agregar Fila", 
                 command=self.add_row, style='Secondary.TButton').pack(side=tk.LEFT, padx=2)
        ttk.Button(parent, text="➖ Eliminar Fila", 
                 command=self.remove_row, style='Secondary.TButton').pack(side=tk.LEFT, padx=2)
        
        if self.current_mode == 'multi':
            ttk.Button(parent, text="📑 Agregar Columna", 
                     command=self.add_column, style='Secondary.TButton').pack(side=tk.LEFT, padx=2)
            ttk.Button(parent, text="🗑 Eliminar Columna", 
                     command=self.remove_column, style='Secondary.TButton').pack(side=tk.LEFT, padx=2)
        
        ttk.Button(parent, text="🔄 Actualizar Datos", 
                 command=self.refresh_data, style='Accent.TButton').pack(side=tk.RIGHT, padx=2)

    def initialize_table(self, parent):
        table_frame = ttk.Frame(parent)
        table_frame.pack(expand=True, fill=tk.BOTH, padx=self.scale(5), pady=self.scale(5))
        
        self.table = Table(table_frame, dataframe=self.df,
                         showtoolbar=True, showstatusbar=True,
                         editable=True)
        self.table.show()
        self.apply_table_theme()
        
        self.table.bind("<Control-v>", self.handle_paste)

    def handle_paste(self, event=None):
        try:
            clipboard = self.root.clipboard_get()
            rows = [row.split('\t') for row in clipboard.split('\n') if row.strip()]
            
            if not rows:
                return
                
            current_row = self.table.getSelectedRow()
            current_col = self.table.getSelectedColumn()
            
            max_cols = len(self.df.columns)
            for row in rows:
                if current_col + len(row) > max_cols:
                    messagebox.showwarning("Advertencia", 
                                         "Los datos pegados exceden el número de columnas disponibles")
                    return
                    
            for i, row in enumerate(rows):
                for j, value in enumerate(row):
                    if current_row + i < len(self.df) and current_col + j < max_cols:
                        try:
                            self.df.iloc[current_row + i, current_col + j] = float(value) if value.strip() else np.nan
                        except ValueError:
                            self.df.iloc[current_row + i, current_col + j] = value
                            
            self.refresh_data()
            
        except Exception as e:
            messagebox.showerror("Error al pegar", f"No se pudo pegar los datos: {str(e)}")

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
                print(f"Error applying table theme: {e}")

    def create_results_tab(self):
        results_tab = ttk.Frame(self.notebook)
        self.notebook.add(results_tab, text="📊 Resultados")
        
        main_frame = ttk.Frame(results_tab)
        main_frame.pack(expand=True, fill=tk.BOTH)
        
        stats_frame = ttk.LabelFrame(main_frame, text="Estadísticas Descriptivas", padding=10)
        stats_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.stats_table = ttk.Treeview(stats_frame, columns=('Variable', 'Media', 'Mediana', 'Moda', 'Desv. Estándar', 'IQR', 'Mínimo', 'Máximo'), 
                                      show='headings', height=5)
        
        self.stats_table.heading('Variable', text='Variable')
        self.stats_table.heading('Media', text='Media')
        self.stats_table.heading('Mediana', text='Mediana')
        self.stats_table.heading('Moda', text='Moda')
        self.stats_table.heading('Desv. Estándar', text='Desv. Estándar')
        self.stats_table.heading('IQR', text='IQR')
        self.stats_table.heading('Mínimo', text='Mínimo')
        self.stats_table.heading('Máximo', text='Máximo')
        
        col_widths = [self.scale(80), self.scale(70), self.scale(70), self.scale(70), 
                     self.scale(90), self.scale(70), self.scale(70), self.scale(70)]
        for col, width in zip(self.stats_table['columns'], col_widths):
            self.stats_table.column(col, width=width, anchor=tk.CENTER)
        
        scrollbar = ttk.Scrollbar(stats_frame, orient=tk.VERTICAL, command=self.stats_table.yview)
        self.stats_table.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.stats_table.pack(expand=True, fill=tk.BOTH)
        
        reg_frame = ttk.LabelFrame(main_frame, text="Resultados de Regresión", padding=10)
        reg_frame.pack(expand=True, fill=tk.BOTH, padx=5, pady=5)
        
        self.results_text = tk.Text(reg_frame, wrap=tk.WORD,
                                  font=('Consolas', self.scale(10)))
        scrollbar = ttk.Scrollbar(reg_frame, command=self.results_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.results_text.config(yscrollcommand=scrollbar.set)
        self.results_text.pack(expand=True, fill=tk.BOTH)
        self.update_text_theme()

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
        self.bins_slider = ttk.Scale(control_frame, from_=5, to=50, orient=tk.HORIZONTAL,
                                    command=lambda e: self.on_bins_change())
        self.bins_slider.set(self.bins)
        self.bins_slider.pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)
        
        self.bins_label = ttk.Label(control_frame, text=f"{self.bins}")
        self.bins_label.pack(side=tk.LEFT, padx=5)
        
        graph_frame = ttk.Frame(main_frame)
        graph_frame.pack(expand=True, fill=tk.BOTH, pady=5)
        
        self.dist_canvas = None
        self.dist_fig = Figure(figsize=(self.scale(10), self.scale(6)))
        self.dist_ax = self.dist_fig.add_subplot(111)
        self.dist_canvas = FigureCanvasTkAgg(self.dist_fig, graph_frame)
        self.dist_canvas.get_tk_widget().pack(expand=True, fill=tk.BOTH)
        
        table_frame = ttk.Frame(main_frame)
        table_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        self.freq_table = ttk.Treeview(table_frame, columns=('Intervalo', 'Frecuencia', 'Frec. Relativa'), 
                                      show='headings', height=5)
        self.freq_table.heading('Intervalo', text='Intervalo')
        self.freq_table.heading('Frecuencia', text='Frecuencia')
        self.freq_table.heading('Frec. Relativa', text='Frec. Relativa')
        
        col_widths = [self.scale(150), self.scale(100), self.scale(100)]
        for col, width in zip(self.freq_table['columns'], col_widths):
            self.freq_table.column(col, width=width, anchor=tk.CENTER)
        
        scrollbar = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=self.freq_table.yview)
        self.freq_table.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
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
            
        try:
            data = self.df[selected_var].dropna()
            if len(data) == 0:
                return
                
            self.dist_ax.clear()
            
            counts, bins, patches = self.dist_ax.hist(data, bins=self.bins, color=self.themes[self.current_theme]['secondary'], 
                                                     alpha=0.7, edgecolor='black', density=False)
            
            bin_centers = 0.5 * (bins[:-1] + bins[1:])
            
            self.dist_ax.plot(bin_centers, counts, color=self.themes[self.current_theme]['primary'], 
                            marker='o', linestyle='-', linewidth=2, markersize=5)
            
            self.dist_ax.set_title(f'Distribución de {selected_var}', color=self.themes[self.current_theme]['fg'])
            self.dist_ax.set_xlabel(selected_var, color=self.themes[self.current_theme]['fg'])
            self.dist_ax.set_ylabel('Frecuencia', color=self.themes[self.current_theme]['fg'])
            self.dist_ax.grid(True, color=self.themes[self.current_theme]['grid'], linestyle='--', alpha=0.7)
            self.dist_ax.set_facecolor(self.themes[self.current_theme]['plot_bg'])
            
            self.update_frequency_table(data, bins, counts)
            
            for spine in self.dist_ax.spines.values():
                spine.set_color(self.themes[self.current_theme]['fg'])
            self.dist_ax.tick_params(colors=self.themes[self.current_theme]['fg'])
            
            self.dist_canvas.draw()
            
        except Exception as e:
            print(f"Error al actualizar gráfico de distribución: {str(e)}")

    def update_frequency_table(self, data, bins, counts):
        for item in self.freq_table.get_children():
            self.freq_table.delete(item)
            
        total = sum(counts)
        rel_freqs = [count/total for count in counts]
        
        for i in range(len(counts)):
            interval = f"{bins[i]:.2f} - {bins[i+1]:.2f}"
            self.freq_table.insert('', 'end', values=(
                interval,
                int(counts[i]),
                f"{rel_freqs[i]:.4f}"
            ))

    def create_graphs_tab(self):
        graphs_tab = ttk.Frame(self.notebook)
        self.notebook.add(graphs_tab, text="📈 Gráficos")
        self.graph_canvas = None

    def create_toolbar(self):
        toolbar = ttk.Frame(self.root)
        toolbar.pack(fill=tk.X, padx=self.scale(5), pady=self.scale(5))
        
        ttk.Button(toolbar, text="🏠 Menú Principal", 
                 command=self.reset_analysis, style='Primary.TButton').pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="⚙ Calcular Regresión", 
                 command=self.calculate_regression, style='Accent.TButton').pack(side=tk.RIGHT, padx=2)
        ttk.Button(toolbar, text="💾 Exportar Resultados", 
                 command=self.export_results, style='Secondary.TButton').pack(side=tk.RIGHT, padx=2)
        ttk.Button(toolbar, text="📊 Calcular Estadísticas", 
                 command=self.calculate_descriptive_stats, style='Secondary.TButton').pack(side=tk.RIGHT, padx=2)

    def calculate_descriptive_stats(self):
        try:
            self.update_dataframe()
            self.validate_data(require_y=False)
            
            if hasattr(self, 'var_selector'):
                self.var_selector['values'] = list(self.df.columns)
                if len(self.df.columns) > 0:
                    self.var_selector.current(0)
                    self.update_distribution_plots()
            
            stats_data = []
            for col in self.df.columns:
                data = self.df[col].dropna()
                if len(data) == 0:
                    continue
                    
                mean = np.mean(data)
                median = np.median(data)
                mode = stats.mode(data, keepdims=True).mode.tolist()
                std = np.std(data)
                q75, q25 = np.percentile(data, [75, 25])
                iqr = q75 - q25
                min_val = np.min(data)
                max_val = np.max(data)
                
                if len(mode) > 1:
                    mode_str = ", ".join([f"{m:.4f}" for m in mode])
                else:
                    mode_str = f"{mode[0]:.4f}" if mode else "N/A"
                
                stats_data.append((
                    col,
                    f"{mean:.4f}",
                    f"{median:.4f}",
                    mode_str,
                    f"{std:.4f}",
                    f"{iqr:.4f}",
                    f"{min_val:.4f}",
                    f"{max_val:.4f}"
                ))
            
            for item in self.stats_table.get_children():
                self.stats_table.delete(item)
                
            for row in stats_data:
                self.stats_table.insert('', 'end', values=row)
                
            messagebox.showinfo("Estadísticas Calculadas", "Se han calculado las estadísticas descriptivas para todas las variables.")
            
        except Exception as e:
            messagebox.showerror("Error", f"No se pudieron calcular las estadísticas: {str(e)}")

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
                
                if self.model.df_resid <= 0:
                    raise ValueError("Los datos producen una regresión perfecta (sin residuos)")
                
                self.show_results()
                self.update_graphs()
                self.calculate_descriptive_stats()
                
                messagebox.showinfo("Análisis completado", "Regresión calculada exitosamente!")
                
        except Exception as e:
            self.model = None
            messagebox.showerror("Error en el cálculo", f"Error: {str(e)}\n\nVerifique sus datos y vuelva a intentarlo")

    def update_dataframe(self):
        try:
            if hasattr(self.table, 'model') and hasattr(self.table.model, 'df'):
                self.df = self.table.model.df.copy()
                self.df = self.df.apply(pd.to_numeric, errors='coerce').dropna()
            else:
                self.df = self.df.apply(pd.to_numeric, errors='coerce').dropna()
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo actualizar los datos: {str(e)}")
            self.df = pd.DataFrame()

    def validate_data(self, require_y=True):
        if len(self.df) < 2:
            raise ValueError("Se requieren al menos 2 filas de datos válidos")
        if self.df.empty:
            raise ValueError("El dataset está vacío después de la limpieza")
        if len(self.df[self.x_cols].columns) == 0:
            raise ValueError("No hay variables independientes seleccionadas")
            
        if require_y and self.y_col not in self.df.columns:
            raise ValueError(f"No se encontró la columna dependiente '{self.y_col}'")
            
        if self.df[self.x_cols].var().min() == 0:
            raise ValueError("Al menos una variable independiente tiene varianza cero")
        if require_y and self.df[self.y_col].var() == 0:
            raise ValueError("La variable dependiente tiene varianza cero")
            
        corr_matrix = self.df[self.x_cols].corr().abs()
        if (corr_matrix.values[np.triu_indices_from(corr_matrix, k=1)] > 0.999).any():
            raise ValueError("Existe multicolinealidad perfecta entre las variables independientes")

    def show_results(self):
        if not hasattr(self, 'results_text') or self.results_text is None:
            return
            
        self.results_text.delete(1.0, tk.END)
        theme = self.themes[self.current_theme]
        y = self.model.model.endog if self.model else None
        
        report = ["=== RESULTADOS DE REGRESIÓN ==="]
        
        try:
            if self.model is None:
                report.append("\nNo hay modelo calculado")
                return
                
            report.append(f"Observaciones: {len(self.df)}")
            
            if not np.isinf(self.model.rsquared):
                report.append(f"R²: {self.model.rsquared:.4f}")
                report.append(f"R² Ajustado: {self.model.rsquared_adj:.4f}")
            else:
                report.append("R²: No calculable (datos perfectamente alineados)")
            
            with np.errstate(divide='ignore', invalid='ignore'):
                y_pred = self.model.predict()
                if len(y_pred) == len(y):
                    report.append(f"MAE: {mean_absolute_error(y, y_pred):.4f}")
                    mse = mean_squared_error(y, y_pred)
                    report.append(f"MSE: {mse:.4f}")
                    report.append(f"RMSE: {np.sqrt(mse):.4f}")
            
            if hasattr(self.model, 'aic') and not np.isinf(self.model.aic):
                report.append(f"AIC: {self.model.aic:.2f}")
            if hasattr(self.model, 'bic') and not np.isinf(self.model.bic):
                report.append(f"BIC: {self.model.bic:.2f}")
            
            if len(self.df) < 8:
                report.append("\nNota: Los tests de normalidad requieren al menos 8 observaciones")
            
            if hasattr(self.model, 'summary'):
                report.append("\nCOEFICIENTES:")
                report.append(self.model.summary().tables[1].as_text())
            
            if self.current_mode == 'multi':
                self.add_vif_to_report(report)
                
        except Exception as e:
            report.append(f"\nError al calcular métricas: {str(e)}")
        
        self.results_text.insert(tk.END, '\n'.join(report))

    def add_vif_to_report(self, report):
        try:
            vif_data = {}
            for i, col in enumerate(self.x_cols):
                try:
                    vif = variance_inflation_factor(self.df[self.x_cols].values, i)
                    vif_data[col] = vif if not np.isinf(vif) else "Inf"
                except:
                    vif_data[col] = "No calculable"
            
            report.append("\nFACTORES DE INFLACIÓN DE VARIANZA (VIF):")
            for col, vif in vif_data.items():
                report.append(f"{col}: {vif}")
        except Exception as e:
            report.append(f"\nError al calcular VIF: {str(e)}")

    def update_graphs(self):
        if not hasattr(self, 'notebook') or len(self.notebook.winfo_children()) < 3:
            return
            
        if self.graph_canvas:
            self.graph_canvas.get_tk_widget().destroy()
        
        theme = self.themes[self.current_theme]
        
        try:
            if self.model is None:
                fig = Figure(figsize=(self.scale(10), self.scale(8)))
                ax = fig.add_subplot(111)
                ax.text(0.5, 0.5, 'No hay datos para graficar', 
                       ha='center', va='center', fontsize=12)
                ax.set_axis_off()
            elif self.current_mode == 'simple':
                fig = self.create_simple_regression_plot(theme)
            else:
                if len(self.x_cols) == 2:
                    fig = Figure(figsize=(self.scale(12), self.scale(10)))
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
                    fig = Figure(figsize=(self.scale(12), self.scale(8)))
                    gs = GridSpec(2, 2, figure=fig)
                    
                    ax1 = fig.add_subplot(gs[:, 0])
                    self.create_correlation_heatmap(ax1, theme)
                    
                    for i in range(min(2, len(self.x_cols))):
                        ax = fig.add_subplot(gs[i, 1])
                        self.create_partial_regression_plot(ax, theme, var_index=i)
                    
                    fig.tight_layout()
        except Exception as e:
            print(f"Error al generar gráficos: {str(e)}")
            fig = Figure(figsize=(self.scale(10), self.scale(8)))
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, f'Error al generar gráficos:\n{str(e)}', 
                   ha='center', va='center', fontsize=10)
            ax.set_axis_off()
        
        self.display_graph(fig)

    def create_partial_regression_plot(self, ax, theme, var_index):
        if var_index >= len(self.x_cols):
            ax.axis('off')
            return
            
        x_var = self.x_cols[var_index]
        x_data = self.df[x_var]
        y_data = self.df[self.y_col]
        
        y_resid = sm.OLS(y_data, sm.add_constant(self.df[self.x_cols].drop(x_var, axis=1))).fit().resid
        x_resid = sm.OLS(x_data, sm.add_constant(self.df[self.x_cols].drop(x_var, axis=1))).fit().resid
        
        ax.scatter(x_resid, y_resid, color=theme['secondary'], label='Datos')
        
        partial_model = sm.OLS(y_resid, sm.add_constant(x_resid)).fit()
        ax.plot(x_resid, partial_model.predict(), color=theme['primary'], 
                linewidth=2, label='Regresión parcial')
        
        ax.set_xlabel(f'Residuos de {x_var}', color=theme['fg'])
        ax.set_ylabel(f'Residuos de {self.y_col}', color=theme['fg'])
        ax.set_title(f'Regresión parcial: {x_var}', color=theme['fg'])
        ax.legend()
        ax.grid(True, color=theme['grid'], linestyle='--', alpha=0.7)
        ax.set_facecolor(theme['plot_bg'])

    def create_simple_regression_plot(self, theme):
        fig = Figure(figsize=(self.scale(10), self.scale(8)))
        ax = fig.add_subplot(111)
        x_data = self.df[self.x_cols[0]]
        y_data = self.df[self.y_col]
        
        ax.scatter(x_data, y_data, color=theme['secondary'], label='Datos observados')
        ax.plot(x_data, self.model.predict(), color=theme['primary'], 
                linewidth=2, label='Línea de regresión')
        
        ax.set_xlabel(self.x_cols[0], color=theme['fg'])
        ax.set_ylabel(self.y_col, color=theme['fg'])
        ax.set_title('Regresión Lineal Simple', color=theme['fg'])
        ax.legend()
        ax.grid(True, color=theme['grid'], linestyle='--', alpha=0.7)
        ax.set_facecolor(theme['plot_bg'])
        
        return fig

    def create_correlation_heatmap(self, ax, theme):
        corr_matrix = self.df.corr()
        sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm',
                   ax=ax, linewidths=0.5, cbar_kws={'label': 'Correlación'})
        ax.set_title('Matriz de Correlación', color=theme['fg'])

    def create_3d_scatter_plot(self, ax, theme):
        x1 = self.df[self.x_cols[0]]
        x2 = self.df[self.x_cols[1]]
        y = self.df[self.y_col]
        
        scatter = ax.scatter(x1, x2, y, c=theme['secondary'], marker='o', label='Datos')
        
        x1_range = np.linspace(x1.min(), x1.max(), 10)
        x2_range = np.linspace(x2.min(), x2.max(), 10)
        x1_grid, x2_grid = np.meshgrid(x1_range, x2_range)
        
        X_pred = pd.DataFrame({
            self.x_cols[0]: x1_grid.ravel(),
            self.x_cols[1]: x2_grid.ravel()
        })
        X_pred = sm.add_constant(X_pred)
        y_pred = self.model.predict(X_pred).values.reshape(x1_grid.shape)
        
        ax.plot_surface(x1_grid, x2_grid, y_pred, 
                       color=theme['primary'], alpha=0.5, label='Plano de regresión')
        
        ax.set_xlabel(self.x_cols[0], color=theme['fg'])
        ax.set_ylabel(self.x_cols[1], color=theme['fg'])
        ax.set_zlabel(self.y_col, color=theme['fg'])
        ax.set_title('Regresión Múltiple 3D', color=theme['fg'])
        ax.grid(True, color=theme['grid'], linestyle='--', alpha=0.7)
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        
        proxy1 = plt.Rectangle((0,0), 1, 1, fc=theme['secondary'])
        proxy2 = plt.Rectangle((0,0), 1, 1, fc=theme['primary'])
        ax.legend([proxy1, proxy2], ['Datos', 'Plano de regresión'])

    def display_graph(self, fig):
        theme = self.themes[self.current_theme]
        for ax in fig.axes:
            ax.tick_params(colors=theme['fg'])
            ax.xaxis.label.set_color(theme['fg'])
            ax.yaxis.label.set_color(theme['fg'])
            if hasattr(ax, 'zaxis'):
                ax.zaxis.label.set_color(theme['fg'])
        
        graphs_tab = self.notebook.winfo_children()[2]
        self.graph_canvas = FigureCanvasTkAgg(fig, graphs_tab)
        self.graph_canvas.draw()
        self.graph_canvas.get_tk_widget().pack(expand=True, fill=tk.BOTH)

    def add_row(self):
        new_row = {col: np.nan for col in self.df.columns}
        self.df = pd.concat([self.df, pd.DataFrame([new_row])], ignore_index=True)
        self.refresh_data()

    def remove_row(self):
        if len(self.df) > 2:
            self.df = self.df.iloc[:-1]
            self.refresh_data()

    def add_column(self):
        new_col = f'X{len(self.x_cols)+1}'
        self.x_cols.append(new_col)
        self.df[new_col] = np.nan
        self.refresh_data()

    def remove_column(self):
        if len(self.x_cols) > 1:
            removed_col = self.x_cols.pop()
            self.df.drop(columns=removed_col, inplace=True)
            self.refresh_data()

    def refresh_data(self):
        if self.table:
            try:
                if hasattr(self.table, 'model'):
                    self.table.model.df = self.df.copy()
                self.table.redraw()
                
                if hasattr(self, 'var_selector'):
                    self.var_selector['values'] = list(self.df.columns)
                    if len(self.df.columns) > 0 and not self.var_selector.get():
                        self.var_selector.current(0)
                        self.update_distribution_plots()
            except Exception as e:
                print(f"Error al actualizar datos: {str(e)}")

    def import_csv(self):
        """Importa un archivo CSV con cualquier estructura de columnas"""
        file_path = filedialog.askopenfilename(
            title="Seleccionar archivo CSV",
            filetypes=[("CSV files", "*.csv"), ("Todos los archivos", "*.*")]
        )
        if not file_path:
            return
            
        try:
            # Intentar leer el CSV con diferentes configuraciones
            try:
                new_df = pd.read_csv(file_path)
            except:
                # Intentar con otro separador
                try:
                    new_df = pd.read_csv(file_path, sep=';')
                except:
                    new_df = pd.read_csv(file_path, sep='\t')
            
            # Validar que el dataframe no esté vacío
            if new_df.empty or len(new_df.columns) == 0:
                raise ValueError("El archivo CSV está vacío o no tiene columnas válidas")
            
            # Si ya hay un workspace iniciado, adaptar los datos
            if self.current_mode is not None:
                self.adapt_imported_data(new_df)
            else:
                # Si no hay workspace, preguntar qué tipo de análisis hacer
                self.setup_from_imported_data(new_df)
                
        except Exception as e:
            messagebox.showerror("Error de importación", 
                               f"No se pudo cargar el archivo:\n{str(e)}\n\nVerifique que el archivo sea un CSV válido.")

    def setup_from_imported_data(self, new_df):
        """Configura el workspace basado en los datos importados"""
        num_cols = len(new_df.columns)
        
        if num_cols < 2:
            messagebox.showerror("Error", "El archivo debe tener al menos 2 columnas (una variable X y una Y)")
            return
        
        # Crear diálogo para seleccionar tipo de regresión y variables
        dialog = tk.Toplevel(self.root)
        dialog.title("Configurar análisis desde CSV")
        dialog.transient(self.root)
        dialog.grab_set()
        
        content_frame = ttk.Frame(dialog, padding=20)
        content_frame.pack(fill=tk.BOTH, expand=True)
        
        # Mostrar información del archivo
        ttk.Label(content_frame, 
                 text=f"Archivo cargado con {len(new_df)} filas y {num_cols} columnas",
                 font=('Segoe UI', 10, 'bold')).grid(row=0, column=0, columnspan=2, pady=10)
        
        # Selector de variable dependiente (Y)
        ttk.Label(content_frame, text="Variable dependiente (Y):").grid(row=1, column=0, pady=5, sticky='w')
        y_var = tk.StringVar(value=new_df.columns[-1])  # Por defecto, última columna
        y_combo = ttk.Combobox(content_frame, textvariable=y_var, 
                              values=list(new_df.columns), state='readonly', width=20)
        y_combo.grid(row=1, column=1, pady=5, padx=5)
        
        # Selector de variables independientes (X)
        ttk.Label(content_frame, text="Variables independientes (X):").grid(row=2, column=0, pady=5, sticky='nw')
        
        x_frame = ttk.Frame(content_frame)
        x_frame.grid(row=2, column=1, pady=5, padx=5, sticky='w')
        
        x_vars = {}
        for i, col in enumerate(new_df.columns):
            if col != new_df.columns[-1]:  # Excluir la última por defecto (asumida como Y)
                var = tk.BooleanVar(value=True)
                ttk.Checkbutton(x_frame, text=col, variable=var).pack(anchor='w')
                x_vars[col] = var
        
        # Botones
        btn_frame = ttk.Frame(content_frame)
        btn_frame.grid(row=3, column=0, columnspan=2, pady=20)
        
        def apply_config():
            selected_y = y_var.get()
            selected_x = [col for col, var in x_vars.items() if var.get() and col != selected_y]
            
            if not selected_x:
                messagebox.showwarning("Advertencia", "Debe seleccionar al menos una variable independiente")
                return
            
            # Configurar el dataframe con las columnas seleccionadas
            self.y_col = 'Y'
            self.x_cols = [f'X{i+1}' for i in range(len(selected_x))]
            
            # Crear nuevo dataframe con nombres estandarizados
            new_data = {}
            for i, x_col in enumerate(selected_x):
                new_data[self.x_cols[i]] = new_df[x_col]
            new_data[self.y_col] = new_df[selected_y]
            
            self.df = pd.DataFrame(new_data)
            
            # Determinar modo
            self.current_mode = 'simple' if len(selected_x) == 1 else 'multi'
            
            dialog.destroy()
            self.setup_workspace(self.current_mode)
            self.refresh_data()
            
            messagebox.showinfo("Importación exitosa", 
                              f"Datos cargados correctamente\n{len(self.df)} registros importados\n" +
                              f"Variables X: {', '.join(selected_x)}\nVariable Y: {selected_y}")
        
        ttk.Button(btn_frame, text="Cancelar", command=dialog.destroy).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Aplicar", command=apply_config).pack(side=tk.LEFT, padx=5)

    def adapt_imported_data(self, new_df):
        """Adapta los datos importados al workspace actual"""
        required_cols = self.x_cols + [self.y_col]
        num_required = len(required_cols)
        num_available = len(new_df.columns)
        
        if num_available < num_required:
            messagebox.showerror("Error", 
                               f"El archivo debe tener al menos {num_required} columnas\n" +
                               f"(Requeridas: {', '.join(required_cols)})")
            return
        
        # Crear diálogo para mapear columnas
        dialog = tk.Toplevel(self.root)
        dialog.title("Mapear columnas del CSV")
        dialog.transient(self.root)
        dialog.grab_set()
        
        content_frame = ttk.Frame(dialog, padding=20)
        content_frame.pack(fill=tk.BOTH, expand=True)
        
        ttk.Label(content_frame, 
                 text="Seleccione qué columna del CSV corresponde a cada variable:",
                 font=('Segoe UI', 10, 'bold')).grid(row=0, column=0, columnspan=2, pady=10)
        
        # Crear selectores para cada variable requerida
        mappings = {}
        for i, req_col in enumerate(required_cols):
            ttk.Label(content_frame, text=f"{req_col}:").grid(row=i+1, column=0, pady=5, sticky='w')
            var = tk.StringVar(value=new_df.columns[min(i, len(new_df.columns)-1)])
            combo = ttk.Combobox(content_frame, textvariable=var, 
                               values=list(new_df.columns), state='readonly', width=25)
            combo.grid(row=i+1, column=1, pady=5, padx=5)
            mappings[req_col] = var
        
        def apply_mapping():
            # Crear nuevo dataframe con el mapeo
            new_data = {}
            selected_cols = [mappings[col].get() for col in required_cols]
            
            # Verificar que no haya duplicados
            if len(selected_cols) != len(set(selected_cols)):
                messagebox.showwarning("Advertencia", "No puede mapear dos variables a la misma columna")
                return
            
            for req_col in required_cols:
                csv_col = mappings[req_col].get()
                new_data[req_col] = new_df[csv_col]
            
            self.df = pd.DataFrame(new_data)
            dialog.destroy()
            self.refresh_data()
            
            messagebox.showinfo("Importación exitosa", 
                              f"Datos cargados correctamente\n{len(self.df)} registros importados")
        
        btn_frame = ttk.Frame(content_frame)
        btn_frame.grid(row=len(required_cols)+1, column=0, columnspan=2, pady=20)
        
        ttk.Button(btn_frame, text="Cancelar", command=dialog.destroy).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Aplicar", command=apply_mapping).pack(side=tk.LEFT, padx=5)

    def export_csv(self):
        file_path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("Todos los archivos", "*.*")]
        )
        if file_path:
            try:
                self.df.to_csv(file_path, index=False)
                messagebox.showinfo("Exportación exitosa", "Datos guardados correctamente")
            except Exception as e:
                messagebox.showerror("Error de exportación", f"No se pudo guardar el archivo:\n{str(e)}")

    def export_results(self):
        file_path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("Todos los archivos", "*.*")]
        )
        if file_path:
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write("=== ESTADÍSTICAS DESCRIPTIVAS ===\n")
                    for item in self.stats_table.get_children():
                        values = self.stats_table.item(item)['values']
                        f.write("\t".join(str(v) for v in values) + "\n")
                    
                    f.write("\n=== RESULTADOS DE REGRESIÓN ===\n")
                    f.write(self.results_text.get(1.0, tk.END))
                    
                messagebox.showinfo("Exportación exitosa", "Resultados guardados correctamente")
            except Exception as e:
                messagebox.showerror("Error de exportación", f"No se pudo guardar el archivo:\n{str(e)}")

    def toggle_theme(self, theme_name):
        self.current_theme = theme_name
        self.root.configure(bg=self.themes[self.current_theme]['bg'])
        self.update_styles()
        
        if hasattr(self, 'results_text') and self.results_text is not None and self.results_text.winfo_exists():
            self.update_text_theme()
            
        if self.table:
            self.apply_table_theme()
            
        if hasattr(self, 'model') and self.model is not None:
            self.update_graphs()
            self.update_distribution_plots()

    def update_text_theme(self):
        if hasattr(self, 'results_text') and self.results_text is not None and self.results_text.winfo_exists():
            theme = self.themes[self.current_theme]
            self.results_text.config(
                bg=theme['table_bg'],
                fg=theme['fg'],
                insertbackground=theme['fg']
            )

    def reset_analysis(self):
        self.df = pd.DataFrame()
        self.x_cols = []
        self.y_col = 'Y'
        self.model = None
        self.create_welcome_screen()

    def show_quick_guide(self):
        guide = """Guía Rápida de Uso:
        
1. Seleccione el tipo de regresión (simple o múltiple)
2. Ingrese datos manualmente o importe un CSV
   - Al importar CSV, puede mapear las columnas a sus variables
   - Acepta cualquier archivo CSV con cualquier nombre de columnas
3. Use los botones para gestionar filas y columnas
4. Calcule la regresión y estadísticas descriptivas
5. Explore resultados en las pestañas:
   - Datos: Ver y editar los datos
   - Resultados: Ver estadísticas y coeficientes
   - Gráficos: Visualizar relaciones entre variables
   - Distribución: Analizar distribución de variables
6. Exporte datos o resultados según necesidad
7. Personalice el tema visual (claro/oscuro)

Importación de CSV:
- Si no hay workspace abierto, podrá seleccionar qué columnas usar
- Si ya hay workspace, mapeará las columnas del CSV a sus variables
- Acepta separadores: coma (,), punto y coma (;) o tabulador

Para nuevos usuarios:
- Use el botón "Ejemplo Rápido" para cargar datos de demostración
- Cada control tiene información emergente al pasar el mouse
- Los mensajes de error explican cómo corregir problemas comunes"""
        messagebox.showinfo("Guía Rápida", guide)

    def load_quick_example(self):
        try:
            if self.current_mode == 'simple':
                example_data = {
                    'X': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                    'Y': [2.1, 3.9, 6.2, 8.1, 9.8, 12.3, 14.1, 16.2, 18.1, 20.0]
                }
            else:
                example_data = {
                    'X1': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                    'X2': [5, 4, 3, 2, 1, 5, 4, 3, 2, 1],
                    'Y': [3.2, 4.8, 6.5, 7.8, 9.1, 10.5, 12.1, 13.8, 15.2, 16.9]
                }
                self.x_cols = ['X1', 'X2']
            
            self.df = pd.DataFrame(example_data)
            self.refresh_data()
            messagebox.showinfo("Ejemplo Cargado", 
                              "Se ha cargado un conjunto de datos de ejemplo.\n" +
                              "Puede calcular la regresión y explorar las estadísticas.")
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo cargar el ejemplo: {str(e)}")

    def clear_widgets(self):
        widgets_to_destroy = [
            self.table, self.notebook, self.graph_canvas
        ]
        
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
                widget.destroy()

if __name__ == "__main__":
    from scipy import stats
    
    root = tk.Tk()
    app = RegressionAnalyzerPro(root)
    root.mainloop()