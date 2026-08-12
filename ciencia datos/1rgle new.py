import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D
from pandastable import Table, config
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import ValueWarning
from statsmodels.stats.outliers_influence import variance_inflation_factor
import warnings
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


class RegressionAnalyzerPro:
    """
    Analizador de Regresión Multivariable
    
    Variables:
    - Temperatura, Altitud, Presión, Inclinación
    - CO2, CH4, NH3, H2S, PM2.5
    """

    def __init__(self, root):
        self.root = root
        self.initialize_variables()
        self.setup_ui()
        self.create_welcome_screen()

    # ==================== INICIALIZACIÓN ====================
    
    def initialize_variables(self):
        """Inicializa todas las variables de instancia"""
        # Variables específicas del proyecto
        self.x_cols = ['Temperatura', 'Altitud', 'Presión', 'Inclinación', 
                       'CO2', 'CH4', 'NH3', 'H2S', 'PM2.5']
        self.y_col = 'Variable_Respuesta'
        
        # Datos
        self.df = pd.DataFrame()
        self.model = None
        self.prediction_history = []
        
        # UI Components
        self.table = None
        self.graph_canvas = None
        self.notebook = None
        self.results_text = None
        self.stats_table = None
        self.freq_table = None
        self.var_selector = None
        self.bins_slider = None
        self.bins_label = None
        self.dist_fig = None
        self.dist_ax = None
        self.dist_canvas = None
        self.toolbar_frame = None
        
        # Estado
        self.current_theme = 'light'
        self.bins = 10

    def setup_ui(self):
        """Configura toda la interfaz de usuario"""
        self.setup_scaling()
        self.initialize_theme()
        self.setup_main_window()
        self.setup_styles()
        self.setup_menu()

    def setup_scaling(self):
        """Configura el escalado para diferentes resoluciones"""
        self.base_width = 1366
        self.base_height = 768
        try:
            screen_w = self.root.winfo_screenwidth()
            screen_h = self.root.winfo_screenheight()
            self.scale_factor = min(
                max(screen_w / self.base_width, 1.0),
                max(screen_h / self.base_height, 1.0)
            )
        except Exception:
            self.scale_factor = 1.0

    def scale(self, size):
        """Escala un tamaño según el factor de escala"""
        return int(size * max(self.scale_factor, 1.0))

    def initialize_theme(self):
        """Define los temas de color"""
        self.themes = {
            'light': {
                'bg': '#F8F9FA',
                'fg': '#212529',
                'primary': '#2B69AF',
                'secondary': '#50E3C2',
                'accent': '#FF6B6B',
                'success': '#28A745',
                'table_bg': '#FFFFFF',
                'grid': '#DEE2E6',
                'plot_bg': '#FFFFFF',
                'card_bg': '#FFFFFF'
            },
            'dark': {
                'bg': '#1A1A1A',
                'fg': '#E9ECEF',
                'primary': '#4A9EFF',
                'secondary': '#20C997',
                'accent': '#FF8787',
                'success': '#40C463',
                'table_bg': '#2D2D2D',
                'grid': '#495057',
                'plot_bg': '#2D2D2D',
                'card_bg': '#2D2D2D'
            }
        }

    def setup_main_window(self):
        """Configura la ventana principal"""
        self.root.title("📊 Analizador de Regresión Multivariable")
        self.root.geometry(f"{self.scale(1400)}x{self.scale(800)}")
        self.root.minsize(self.scale(1000), self.scale(600))
        theme = self.themes[self.current_theme]
        self.root.configure(bg=theme['bg'])

    def setup_styles(self):
        """Configura los estilos de ttk"""
        self.style = ttk.Style()
        try:
            self.style.theme_use('clam')
        except Exception:
            pass
        self.update_styles()

    def update_styles(self):
        """Actualiza los estilos según el tema actual"""
        theme = self.themes[self.current_theme]
        
        self.style.configure('.', 
            background=theme['bg'],
            foreground=theme['fg'],
            font=('Segoe UI', max(9, self.scale(10)))
        )
        
        self.style.configure('TFrame', background=theme['bg'])
        self.style.configure('TLabel', 
            background=theme['bg'],
            foreground=theme['fg']
        )
        self.style.configure('TLabelframe', 
            background=theme['bg'],
            foreground=theme['fg']
        )
        self.style.configure('TLabelframe.Label', 
            background=theme['bg'],
            foreground=theme['fg'],
            font=('Segoe UI', self.scale(10), 'bold')
        )
        
        self.style.configure('Primary.TButton',
            background=theme['primary'],
            foreground='white',
            font=('Segoe UI', self.scale(10), 'bold'),
            padding=(10, 5)
        )
        
        self.style.configure('Secondary.TButton',
            background=theme['secondary'],
            foreground='white',
            font=('Segoe UI', self.scale(9)),
            padding=(8, 4)
        )
        
        self.style.configure('Accent.TButton',
            background=theme['accent'],
            foreground='white',
            font=('Segoe UI', self.scale(10), 'bold'),
            padding=(10, 5)
        )
        
        self.style.configure('Success.TButton',
            background=theme['success'],
            foreground='white',
            font=('Segoe UI', self.scale(9)),
            padding=(8, 4)
        )

    def setup_menu(self):
        """Crea la barra de menú"""
        menubar = tk.Menu(self.root)
        
        # Menú Archivo
        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="🆕 Nuevo análisis", command=self.reset_analysis)
        file_menu.add_separator()
        file_menu.add_command(label="📁 Importar CSV", command=self.import_csv)
        file_menu.add_command(label="💾 Exportar CSV", command=self.export_csv)
        file_menu.add_command(label="📄 Exportar Resultados", command=self.export_results)
        file_menu.add_separator()
        file_menu.add_command(label="❌ Salir", command=self.root.quit)

        # Menú Tema
        theme_menu = tk.Menu(menubar, tearoff=0)
        theme_menu.add_command(label="☀️ Tema Claro", command=lambda: self.toggle_theme('light'))
        theme_menu.add_command(label="🌙 Tema Oscuro", command=lambda: self.toggle_theme('dark'))

        # Menú Ayuda
        help_menu = tk.Menu(menubar, tearoff=0)
        help_menu.add_command(label="📖 Guía Rápida", command=self.show_quick_guide)
        help_menu.add_command(label="🎯 Cargar Ejemplo", command=self.load_quick_example)
        help_menu.add_command(label="ℹ️ Acerca de", command=self.show_about)

        menubar.add_cascade(label="Archivo", menu=file_menu)
        menubar.add_cascade(label="Tema", menu=theme_menu)
        menubar.add_cascade(label="Ayuda", menu=help_menu)
        
        self.root.config(menu=menubar)

    # ==================== PANTALLA DE BIENVENIDA ====================

    def create_welcome_screen(self):
        """Crea la pantalla de bienvenida"""
        self.clear_widgets()
        theme = self.themes[self.current_theme]
        
        main_frame = ttk.Frame(self.root)
        main_frame.pack(expand=True, fill=tk.BOTH, padx=self.scale(40), pady=self.scale(40))

        # Header
        header_frame = ttk.Frame(main_frame)
        header_frame.pack(pady=self.scale(30))
        
        title = ttk.Label(
            header_frame,
            text="📊 Analizador de Regresión Multivariable",
            font=('Segoe UI', self.scale(28), 'bold'),
            foreground=theme['primary']
        )
        title.pack()
        
        subtitle = ttk.Label(
            header_frame,
            text="Análisis completo con variables ambientales y de calidad del aire",
            font=('Segoe UI', self.scale(12)),
            foreground=theme['fg']
        )
        subtitle.pack(pady=self.scale(5))

        # Información de variables
        vars_frame = ttk.LabelFrame(main_frame, text="Variables del Modelo", padding=20)
        vars_frame.pack(fill=tk.BOTH, expand=True, pady=20)
        
        # Variables independientes
        x_frame = ttk.Frame(vars_frame)
        x_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10)
        
        ttk.Label(
            x_frame,
            text="Variables Independientes:",
            font=('Segoe UI', self.scale(12), 'bold')
        ).pack(anchor='w', pady=5)
        
        vars_text = "\n".join([f"• {var}" for var in self.x_cols])
        ttk.Label(
            x_frame,
            text=vars_text,
            font=('Segoe UI', self.scale(10)),
            justify=tk.LEFT
        ).pack(anchor='w', padx=20)
        
        # Variable dependiente
        y_frame = ttk.Frame(vars_frame)
        y_frame.pack(side=tk.LEFT, fill=tk.BOTH, padx=10)
        
        ttk.Label(
            y_frame,
            text="Variable Dependiente:",
            font=('Segoe UI', self.scale(12), 'bold')
        ).pack(anchor='w', pady=5)
        
        ttk.Label(
            y_frame,
            text=f"• {self.y_col}",
            font=('Segoe UI', self.scale(10))
        ).pack(anchor='w', padx=20)

        # Botón para comenzar
        btn_frame = ttk.Frame(main_frame)
        btn_frame.pack(pady=30)
        
        ttk.Button(
            btn_frame,
            text="🚀 Comenzar Análisis",
            command=self.setup_workspace,
            style='Primary.TButton'
        ).pack()

    def setup_workspace(self):
        """Configura el espacio de trabajo"""
        self.initialize_dataframe()
        self.clear_widgets()
        
        # Crear notebook
        self.create_notebook()
        
        # Crear toolbar inferior
        self.create_bottom_toolbar()
        
        # Forzar actualización
        self.root.update_idletasks()
        
        messagebox.showinfo(
            "🎯 Workspace Configurado",
            f"Regresión Multivariable con {len(self.x_cols)} variables\n\n"
            f"📋 Ingrese datos en la pestaña 'Datos'\n"
            f"⚙️ Use el BOTÓN DORADO para calcular regresión\n"
            f"📊 Vea resultados en las pestañas"
        )

    def initialize_dataframe(self):
        """Inicializa el DataFrame con las columnas específicas"""
        cols = self.x_cols + [self.y_col]
        self.df = pd.DataFrame(columns=cols)
        # Agregar filas vacías iniciales
        empty_rows = pd.DataFrame([[np.nan] * len(cols)] * 10, columns=cols)
        self.df = pd.concat([self.df, empty_rows], ignore_index=True)

    def create_notebook(self):
        """Crea el notebook con todas las pestañas"""
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(
            expand=True,
            fill=tk.BOTH,
            padx=self.scale(10),
            pady=(self.scale(10), 0)
        )
        
        self.create_data_tab()
        self.create_results_tab()
        self.create_graphs_tab()
        self.create_distribution_tab()
        self.create_diagnostics_tab()

    # ==================== PESTAÑA DE DATOS ====================

    def create_data_tab(self):
        """Crea la pestaña de datos"""
        data_tab = ttk.Frame(self.notebook)
        self.notebook.add(data_tab, text="📋 Datos")
        
        # Toolbar superior
        toolbar = ttk.Frame(data_tab)
        toolbar.pack(fill=tk.X, padx=self.scale(10), pady=self.scale(10))
        
        btn_config = [
            ("➕ Agregar Fila", self.add_row, 'Success.TButton'),
            ("➖ Eliminar Fila", self.remove_row, 'Secondary.TButton'),
            ("🔁 Limpiar NaN", self.dropna_prompt, 'Secondary.TButton'),
            ("🔄 Actualizar", self.refresh_data, 'Accent.TButton'),
        ]
        
        for text, command, style in btn_config:
            ttk.Button(
                toolbar,
                text=text,
                command=command,
                style=style
            ).pack(side=tk.LEFT, padx=3)
        
        # Botón grande de calcular regresión
        calc_frame = tk.Frame(data_tab, bg='#FFD700', relief='raised', borderwidth=3)
        calc_frame.pack(fill=tk.X, padx=self.scale(10), pady=self.scale(5))
        
        calc_btn = tk.Button(
            calc_frame,
            text="⚙️ CALCULAR REGRESIÓN MULTIVARIABLE",
            command=self.calculate_regression,
            font=('Segoe UI', self.scale(14), 'bold'),
            bg='#FFD700',
            fg='#000000',
            activebackground='#FFA500',
            relief='raised',
            borderwidth=3,
            cursor='hand2',
            height=2
        )
        calc_btn.pack(fill=tk.X, padx=5, pady=5)
        
        # Tabla
        self.initialize_table(data_tab)

    def initialize_table(self, parent):
        """Inicializa la tabla de datos"""
        table_frame = ttk.Frame(parent)
        table_frame.pack(
            expand=True,
            fill=tk.BOTH,
            padx=self.scale(10),
            pady=self.scale(10)
        )
        
        self.table = Table(
            table_frame,
            dataframe=self.df,
            showtoolbar=True,
            showstatusbar=True,
            editable=True
        )
        self.table.show()
        self.apply_table_theme()

    def apply_table_theme(self):
        """Aplica el tema a la tabla"""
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
                print(f"Error al aplicar tema a tabla: {e}")

    def dropna_prompt(self):
        """Solicita confirmación para eliminar filas con NaN"""
        if messagebox.askyesno(
            "Limpiar datos",
            "¿Desea eliminar todas las filas con valores faltantes (NaN)?"
        ):
            original_len = len(self.df)
            self.df = self.df.dropna().reset_index(drop=True)
            removed = original_len - len(self.df)
            self.refresh_data()
            messagebox.showinfo(
                "Datos limpiados",
                f"Se eliminaron {removed} filas con valores faltantes."
            )

    # ==================== PESTAÑA DE RESULTADOS ====================

    def create_results_tab(self):
        """Crea la pestaña de resultados"""
        results_tab = ttk.Frame(self.notebook)
        self.notebook.add(results_tab, text="📊 Resultados")
        
        main_frame = ttk.Frame(results_tab)
        main_frame.pack(expand=True, fill=tk.BOTH, padx=10, pady=10)
        
        # Estadísticas Descriptivas
        stats_frame = ttk.LabelFrame(
            main_frame,
            text="📈 Estadísticas Descriptivas",
            padding=10
        )
        stats_frame.pack(fill=tk.X, pady=(0, 10))
        
        stats_container = ttk.Frame(stats_frame)
        stats_container.pack(expand=True, fill=tk.BOTH)
        
        self.stats_table = ttk.Treeview(
            stats_container,
            columns=('Variable', 'N', 'Media', 'Mediana', 'Desv.Est', 'Min', 'Max'),
            show='headings',
            height=8
        )
        
        for col in self.stats_table['columns']:
            self.stats_table.heading(col, text=col)
            self.stats_table.column(col, width=self.scale(120), anchor='center')
        
        stats_scroll = ttk.Scrollbar(
            stats_container,
            orient=tk.VERTICAL,
            command=self.stats_table.yview
        )
        self.stats_table.configure(yscrollcommand=stats_scroll.set)
        
        self.stats_table.pack(side=tk.LEFT, expand=True, fill=tk.BOTH)
        stats_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Resultados de Regresión
        reg_frame = ttk.LabelFrame(
            main_frame,
            text="🔢 Resultados de Regresión Multivariable",
            padding=10
        )
        reg_frame.pack(expand=True, fill=tk.BOTH)
        
        text_container = ttk.Frame(reg_frame)
        text_container.pack(expand=True, fill=tk.BOTH)
        
        theme = self.themes[self.current_theme]
        self.results_text = tk.Text(
            text_container,
            wrap=tk.WORD,
            font=('Consolas', self.scale(9)),
            bg=theme['table_bg'],
            fg=theme['fg']
        )
        
        results_scroll = ttk.Scrollbar(
            text_container,
            command=self.results_text.yview
        )
        self.results_text.config(yscrollcommand=results_scroll.set)
        
        self.results_text.pack(side=tk.LEFT, expand=True, fill=tk.BOTH)
        results_scroll.pack(side=tk.RIGHT, fill=tk.Y)

    # ==================== PESTAÑA DE GRÁFICOS ====================

    def create_graphs_tab(self):
        """Crea la pestaña de gráficos"""
        graphs_tab = ttk.Frame(self.notebook)
        self.notebook.add(graphs_tab, text="📈 Gráficos")
        
        toolbar = ttk.Frame(graphs_tab)
        toolbar.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Label(
            toolbar,
            text="📊 Gráficos de Regresión Multivariable",
            font=('Segoe UI', self.scale(12), 'bold')
        ).pack(side=tk.LEFT, padx=10)
        
        ttk.Button(
            toolbar,
            text="🔄 Actualizar Gráficos",
            command=self.update_graphs,
            style='Primary.TButton'
        ).pack(side=tk.RIGHT, padx=5)
        
        self.graphs_container = ttk.Frame(graphs_tab)
        self.graphs_container.pack(expand=True, fill=tk.BOTH, padx=10, pady=10)

    # ==================== PESTAÑA DE DISTRIBUCIÓN ====================

    def create_distribution_tab(self):
        """Crea la pestaña de distribución"""
        dist_tab = ttk.Frame(self.notebook)
        self.notebook.add(dist_tab, text="📉 Distribución")
        
        main_frame = ttk.Frame(dist_tab)
        main_frame.pack(expand=True, fill=tk.BOTH, padx=15, pady=15)
        
        control_frame = ttk.LabelFrame(main_frame, text="Configuración", padding=10)
        control_frame.pack(fill=tk.X, pady=(0, 10))
        
        var_frame = ttk.Frame(control_frame)
        var_frame.pack(side=tk.LEFT, padx=10)
        
        ttk.Label(var_frame, text="Variable:").pack(side=tk.LEFT, padx=5)
        self.var_selector = ttk.Combobox(var_frame, state='readonly', width=20)
        self.var_selector.pack(side=tk.LEFT, padx=5)
        self.var_selector.bind('<<ComboboxSelected>>', self.update_distribution_plots)
        
        bins_frame = ttk.Frame(control_frame)
        bins_frame.pack(side=tk.LEFT, padx=20, fill=tk.X, expand=True)
        
        ttk.Label(bins_frame, text="Bins:").pack(side=tk.LEFT, padx=5)
        self.bins_slider = ttk.Scale(
            bins_frame,
            from_=5,
            to=50,
            orient=tk.HORIZONTAL
        )
        self.bins_slider.set(self.bins)
        self.bins_slider.pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)
        
        self.bins_label = ttk.Label(bins_frame, text=f"{self.bins}")
        self.bins_label.pack(side=tk.LEFT, padx=5)
        
        try:
            self.bins_slider.configure(command=lambda e: self.on_bins_change())
        except:
            pass
        
        graph_frame = ttk.LabelFrame(main_frame, text="Histograma y Polígono de Frecuencia", padding=10)
        graph_frame.pack(expand=True, fill=tk.BOTH, pady=(0, 10))
        
        self.dist_fig = Figure(figsize=(10, 6), dpi=100)
        self.dist_ax = self.dist_fig.add_subplot(111)
        self.dist_canvas = FigureCanvasTkAgg(self.dist_fig, graph_frame)
        self.dist_canvas.get_tk_widget().pack(expand=True, fill=tk.BOTH)
        
        table_frame = ttk.LabelFrame(main_frame, text="Tabla de Frecuencias", padding=10)
        table_frame.pack(fill=tk.BOTH, pady=(0, 10))
        
        table_container = ttk.Frame(table_frame)
        table_container.pack(expand=True, fill=tk.BOTH)
        
        self.freq_table = ttk.Treeview(
            table_container,
            columns=('Intervalo', 'Frecuencia', 'Frec. Relativa', 'Frec. Acumulada'),
            show='headings',
            height=8
        )
        
        for col in self.freq_table['columns']:
            self.freq_table.heading(col, text=col)
            self.freq_table.column(col, width=self.scale(150), anchor='center')
        
        freq_scroll = ttk.Scrollbar(
            table_container,
            orient=tk.VERTICAL,
            command=self.freq_table.yview
        )
        self.freq_table.configure(yscrollcommand=freq_scroll.set)
        
        self.freq_table.pack(side=tk.LEFT, expand=True, fill=tk.BOTH)
        freq_scroll.pack(side=tk.RIGHT, fill=tk.Y)

    def on_bins_change(self):
        """Maneja el cambio en el número de bins"""
        self.bins = int(float(self.bins_slider.get()))
        self.bins_label.config(text=f"{self.bins}")
        self.update_distribution_plots()

    def update_distribution_plots(self, event=None):
        """Actualiza los gráficos de distribución"""
        if not hasattr(self, 'var_selector') or not hasattr(self, 'dist_ax'):
            return
        
        selected_var = self.var_selector.get()
        if not selected_var or selected_var not in self.df.columns:
            return
        
        data = self.df[selected_var].dropna()
        if data.empty or len(data) < 2:
            return
        
        try:
            self.dist_ax.clear()
            
            counts, bins, patches = self.dist_ax.hist(
                data,
                bins=self.bins,
                alpha=0.7,
                edgecolor='black',
                color='steelblue',
                label='Histograma'
            )
            
            bin_centers = 0.5 * (bins[:-1] + bins[1:])
            self.dist_ax.plot(
                bin_centers,
                counts,
                marker='o',
                linestyle='-',
                linewidth=2.5,
                markersize=8,
                color='red',
                label='Polígono de Frecuencia'
            )
            
            self.dist_ax.set_xlabel(selected_var, fontsize=12, fontweight='bold')
            self.dist_ax.set_ylabel('Frecuencia', fontsize=12, fontweight='bold')
            self.dist_ax.set_title(
                f'Distribución de {selected_var}',
                fontsize=14,
                fontweight='bold'
            )
            self.dist_ax.legend(loc='best', fontsize=10)
            self.dist_ax.grid(True, alpha=0.3)
            
            self.dist_fig.tight_layout()
            self.dist_canvas.draw()
            
            self.update_frequency_table(data, bins, counts)
        except Exception as e:
            print(f"Error al actualizar distribución: {e}")

    def update_frequency_table(self, data, bins, counts):
        """Actualiza la tabla de frecuencias"""
        for item in self.freq_table.get_children():
            self.freq_table.delete(item)
        
        total = sum(counts) if len(counts) else 1
        cumulative = 0
        
        for i in range(len(counts)):
            freq = int(counts[i])
            rel_freq = counts[i] / total
            cumulative += rel_freq
            
            interval = f"[{bins[i]:.4f}, {bins[i+1]:.4f})"
            
            self.freq_table.insert('', 'end', values=(
                interval,
                freq,
                f"{rel_freq:.4f}",
                f"{cumulative:.4f}"
            ))

    # ==================== PESTAÑA DE DIAGNÓSTICOS ====================

    def create_diagnostics_tab(self):
        """Crea la pestaña de diagnósticos"""
        diag_tab = ttk.Frame(self.notebook)
        self.notebook.add(diag_tab, text="🔍 Diagnósticos")
        
        toolbar = ttk.Frame(diag_tab)
        toolbar.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Label(
            toolbar,
            text="🔬 Diagnósticos del Modelo Multivariable",
            font=('Segoe UI', self.scale(12), 'bold')
        ).pack(side=tk.LEFT, padx=10)
        
        ttk.Button(
            toolbar,
            text="🔄 Actualizar Diagnósticos",
            command=self.update_diagnostics,
            style='Primary.TButton'
        ).pack(side=tk.RIGHT, padx=5)
        
        self.diagnostics_container = ttk.Frame(diag_tab)
        self.diagnostics_container.pack(expand=True, fill=tk.BOTH, padx=10, pady=10)

    # ==================== BARRA INFERIOR ====================

    def create_bottom_toolbar(self):
        """Crea la barra de herramientas inferior"""
        theme = self.themes[self.current_theme]
        
        if self.toolbar_frame:
            self.toolbar_frame.destroy()
        
        self.toolbar_frame = tk.Frame(
            self.root,
            bg='#FF4444',
            relief='raised',
            borderwidth=5,
            height=80
        )
        self.toolbar_frame.pack(fill=tk.X, side=tk.BOTTOM, padx=0, pady=0)
        self.toolbar_frame.pack_propagate(False)
        
        inner_frame = tk.Frame(self.toolbar_frame, bg='#FF4444')
        inner_frame.pack(expand=True, fill=tk.BOTH, padx=20, pady=10)
        
        info_label = tk.Label(
            inner_frame,
            text="⚠️ ACCIONES PRINCIPALES ⚠️",
            font=('Segoe UI', self.scale(14), 'bold'),
            bg='#FF4444',
            fg='white'
        )
        info_label.pack(side=tk.LEFT, padx=20)
        
        btn_container = tk.Frame(inner_frame, bg='#FF4444')
        btn_container.pack(side=tk.RIGHT, fill=tk.Y)
        
        # BOTÓN PRINCIPAL DE REGRESIÓN
        regression_btn = tk.Button(
            btn_container,
            text="⚙️ CALCULAR\nREGRESIÓN",
            command=self.calculate_regression,
            font=('Segoe UI', self.scale(14), 'bold'),
            bg="#FF1900",
            fg='#000000',
            activebackground="#FF0D00",
            relief='raised',
            borderwidth=4,
            cursor='hand2',
            width=18,
            height=3
        )
        regression_btn.pack(side=tk.LEFT, padx=10)
        
        def on_enter(e):
            regression_btn['bg'] = "#FF0000"
            
        def on_leave(e):
            regression_btn['bg'] = "#FF1900"
            
        regression_btn.bind('<Enter>', on_enter)
        regression_btn.bind('<Leave>', on_leave)
        
        other_buttons = [
            ("📉 Estadísticas", self.calculate_descriptive_stats, '#4CAF50'),
            ("🔮 Predecir", self.open_prediction_dialog, '#2196F3'),
            ("💾 Exportar", self.export_results, '#9C27B0'),
        ]
        
        for text, command, color in other_buttons:
            btn = tk.Button(
                btn_container,
                text=text,
                command=command,
                font=('Segoe UI', self.scale(10)),
                bg=color,
                fg='white',
                activebackground=color,
                relief='raised',
                borderwidth=2,
                width=12,
                height=2
            )
            btn.pack(side=tk.LEFT, padx=5)

    # ==================== CÁLCULOS ESTADÍSTICOS ====================

    def calculate_descriptive_stats(self):
        """Calcula estadísticas descriptivas"""
        try:
            self.calculate_descriptive_stats_silent()
            
            if hasattr(self, 'notebook'):
                self.notebook.select(1)
            
            messagebox.showinfo(
                "✅ Éxito",
                "Estadísticas descriptivas calculadas correctamente.\n"
                "Revise la pestaña 'Resultados'."
            )
            
        except Exception as e:
            messagebox.showerror("Error", f"Error al calcular estadísticas:\n{str(e)}")

    def calculate_descriptive_stats_silent(self):
        """Calcula estadísticas descriptivas sin mostrar mensajes"""
        self.update_dataframe()
        
        if self.df.empty:
            return
        
        for item in self.stats_table.get_children():
            self.stats_table.delete(item)
        
        stats_data = []
        for col in self.df.columns:
            if pd.api.types.is_numeric_dtype(self.df[col]):
                data = self.df[col].dropna()
                
                if len(data) == 0:
                    continue
                
                n = len(data)
                mean = np.mean(data)
                median = np.median(data)
                std = np.std(data, ddof=1) if n > 1 else 0.0
                min_val = np.min(data)
                max_val = np.max(data)
                
                stats_data.append((
                    col,
                    n,
                    f"{mean:.4f}",
                    f"{median:.4f}",
                    f"{std:.4f}",
                    f"{min_val:.4f}",
                    f"{max_val:.4f}"
                ))
        
        for row in stats_data:
            self.stats_table.insert('', 'end', values=row)
        
        if hasattr(self, 'var_selector'):
            numeric_cols = [col for col in self.df.columns 
                          if pd.api.types.is_numeric_dtype(self.df[col])]
            self.var_selector['values'] = numeric_cols
            if numeric_cols:
                self.var_selector.current(0)
                self.update_distribution_plots()

    def calculate_regression(self):
        """Calcula el modelo de regresión multivariable"""
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=ValueWarning)
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                
                self.update_dataframe()
                
                if self.df.empty:
                    raise ValueError("No hay datos en la tabla. Por favor ingrese datos.")
                
                self.validate_data()
                
                cols_needed = self.x_cols + [self.y_col]
                df_clean = self.df[cols_needed].dropna()
                
                if len(df_clean) < 2:
                    raise ValueError(
                        f"Se necesitan al menos 2 observaciones completas.\n"
                        f"Actualmente hay {len(df_clean)} observaciones válidas."
                    )
                
                n_obs = len(df_clean)
                n_params = len(self.x_cols) + 1
                
                if n_obs <= n_params:
                    raise ValueError(
                        f"Necesita al menos {n_params + 1} observaciones válidas.\n"
                        f"Actualmente tiene {n_obs} observaciones."
                    )
                
                X = df_clean[self.x_cols]
                y = df_clean[self.y_col]
                
                X = sm.add_constant(X)
                
                with np.errstate(divide='ignore', invalid='ignore'):
                    self.model = sm.OLS(y, X).fit()
                
                if self.model is None or not hasattr(self.model, 'params'):
                    raise ValueError("El modelo no generó parámetros válidos")
                
                self.show_results()
                
                if hasattr(self, 'notebook'):
                    self.notebook.select(1)
                
                self.update_graphs()
                self.update_diagnostics()
                
                if not self.stats_table.get_children():
                    self.calculate_descriptive_stats_silent()
                
                messagebox.showinfo(
                    "✅ Análisis Completado",
                    f"Modelo de regresión multivariable calculado!\n\n"
                    f"📊 Observaciones: {int(self.model.nobs)}\n"
                    f"📈 R² = {self.model.rsquared:.4f}\n"
                    f"📉 R² Ajustado = {self.model.rsquared_adj:.4f}\n\n"
                    f"Variables: {len(self.x_cols)} independientes"
                )
                
        except ValueError as ve:
            self.model = None
            messagebox.showerror("Error de Validación", str(ve))
        except Exception as e:
            self.model = None
            import traceback
            error_msg = f"Error al calcular regresión:\n{str(e)}"
            messagebox.showerror("Error en Regresión", error_msg)
            traceback.print_exc()

    def update_dataframe(self):
        """Actualiza el DataFrame desde la tabla"""
        try:
            if hasattr(self.table, 'model') and hasattr(self.table.model, 'df'):
                self.df = self.table.model.df.copy()
            
            for col in self.df.columns:
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce')
            
            self.df = self.df.dropna(how='all').reset_index(drop=True)
            
        except Exception as e:
            messagebox.showerror("Error", f"Error al actualizar datos:\n{str(e)}")
            self.df = pd.DataFrame()

    def validate_data(self):
        """Valida los datos antes del análisis"""
        if self.df.empty:
            raise ValueError("El conjunto de datos está vacío")
        
        required_cols = self.x_cols + [self.y_col]
        missing_cols = [col for col in required_cols if col not in self.df.columns]
        
        if missing_cols:
            raise ValueError(f"Faltan columnas: {', '.join(missing_cols)}")
        
        valid_data = self.df[required_cols].dropna()
        
        if len(valid_data) < 2:
            raise ValueError("Se requieren al menos 2 observaciones válidas")
        
        for col in self.x_cols:
            if valid_data[col].var() == 0:
                raise ValueError(f"La variable {col} tiene varianza cero")
        
        if valid_data[self.y_col].var() == 0:
            raise ValueError(f"La variable dependiente tiene varianza cero")

    def show_results(self):
        """Muestra los resultados del modelo"""
        if self.results_text is None or self.model is None:
            return
        
        self.results_text.delete(1.0, tk.END)
        
        report = []
        report.append("=" * 80)
        report.append("RESULTADOS DE REGRESIÓN MULTIVARIABLE")
        report.append("=" * 80)
        report.append("")
        
        report.append("INFORMACIÓN DEL MODELO:")
        report.append(f"  Tipo: Regresión Lineal Múltiple")
        report.append(f"  Observaciones: {int(self.model.nobs)}")
        report.append(f"  Variables independientes: {len(self.x_cols)}")
        report.append("")
        
        report.append("BONDAD DE AJUSTE:")
        report.append(f"  R²:                 {self.model.rsquared:.6f}")
        report.append(f"  R² Ajustado:        {self.model.rsquared_adj:.6f}")
        
        try:
            y_true = self.model.model.endog
            y_pred = self.model.predict()
            
            mae = mean_absolute_error(y_true, y_pred)
            mse = mean_squared_error(y_true, y_pred)
            rmse = np.sqrt(mse)
            
            report.append(f"  MAE:                {mae:.6f}")
            report.append(f"  RMSE:               {rmse:.6f}")
        except:
            pass
        
        try:
            report.append(f"  AIC:                {self.model.aic:.4f}")
            report.append(f"  BIC:                {self.model.bic:.4f}")
        except:
            pass
        
        report.append("")
        
        report.append("COEFICIENTES:")
        report.append(f"{'Variable':<20} {'Coef.':<15} {'Std Err':<15} {'t':<10} {'P>|t|':<10}")
        report.append("-" * 80)
        
        for param_name in self.model.params.index:
            coef = self.model.params[param_name]
            stderr = self.model.bse[param_name]
            t_val = self.model.tvalues[param_name]
            p_val = self.model.pvalues[param_name]
            
            display_name = "Intercepto" if param_name == "const" else param_name
            
            sig = ""
            if p_val < 0.001:
                sig = "***"
            elif p_val < 0.01:
                sig = "**"
            elif p_val < 0.05:
                sig = "*"
            
            report.append(
                f"{display_name:<20} {coef:>14.6f} {stderr:>14.6f} "
                f"{t_val:>9.4f} {p_val:>9.6f} {sig}"
            )
        
        report.append("")
        report.append("Significancia: *** p<0.001, ** p<0.01, * p<0.05")
        report.append("")
        
        report.append("ECUACIÓN DE REGRESIÓN:")
        eq = self.build_equation_string()
        report.append(f"  {eq}")
        report.append("")
        
        if len(self.x_cols) > 1:
            report.append("FACTOR DE INFLACIÓN DE VARIANZA (VIF):")
            try:
                X_for_vif = self.df[self.x_cols].dropna()
                if len(X_for_vif) > len(self.x_cols):
                    for i, col in enumerate(self.x_cols):
                        vif = variance_inflation_factor(X_for_vif.values, i)
                        interpretation = "Bajo" if vif < 5 else "Moderado" if vif < 10 else "Alto"
                        report.append(f"  {col:<20} {vif:>10.4f}  ({interpretation})")
                    report.append("")
                    report.append("  Interpretación: VIF < 5 (Bajo), 5-10 (Moderado), >10 (Alto)")
            except Exception as e:
                report.append(f"  No se pudo calcular VIF")
            report.append("")
        
        try:
            report.append("PRUEBA F:")
            report.append(f"  F-statistic:        {self.model.fvalue:.4f}")
            report.append(f"  Prob (F-statistic): {self.model.f_pvalue:.6f}")
            report.append("")
        except:
            pass
        
        report.append("=" * 80)
        
        self.results_text.insert(tk.END, "\n".join(report))

    def build_equation_string(self):
        """Construye la ecuación de regresión"""
        if self.model is None:
            return ""
        
        params = self.model.params
        terms = []
        
        const = params.get('const', 0.0)
        terms.append(f"{const:.4f}")
        
        for x_col in self.x_cols:
            coef = params.get(x_col, 0.0)
            if coef >= 0:
                terms.append(f"+ {coef:.4f}·{x_col}")
            else:
                terms.append(f"- {abs(coef):.4f}·{x_col}")
        
        equation = f"{self.y_col} = {terms[0]}"
        for term in terms[1:]:
            equation += f" {term}"
        
        return equation

    # ==================== GRÁFICOS ====================

    def update_graphs(self):
        """Actualiza los gráficos de regresión multivariable"""
        if self.model is None:
            for widget in self.graphs_container.winfo_children():
                widget.destroy()
            
            msg_label = ttk.Label(
                self.graphs_container,
                text="⚠️ No hay modelo calculado\n\nCalcule la regresión primero",
                font=('Segoe UI', self.scale(14)),
                justify=tk.CENTER
            )
            msg_label.pack(expand=True)
            return
        
        for widget in self.graphs_container.winfo_children():
            widget.destroy()
        
        theme = self.themes[self.current_theme]
        
        try:
            fig = self.create_multiple_regression_plots(theme)
            
            canvas = FigureCanvasTkAgg(fig, self.graphs_container)
            canvas.draw()
            canvas.get_tk_widget().pack(expand=True, fill=tk.BOTH)
            
            self.notebook.select(2)
            
        except Exception as e:
            messagebox.showerror("Error", f"Error al generar gráficos:\n{str(e)}")
            import traceback
            traceback.print_exc()

    def create_multiple_regression_plots(self, theme):
        """Crea gráficos para regresión multivariable"""
        fig = Figure(figsize=(16, 12), dpi=100)
        fig.patch.set_facecolor(theme['plot_bg'])
        
        gs = GridSpec(3, 2, figure=fig, hspace=0.35, wspace=0.3,
                     left=0.08, right=0.95, top=0.93, bottom=0.05)
        
        # 1. Matriz de correlación
        ax1 = fig.add_subplot(gs[0, :])
        self.plot_correlation_matrix(ax1, theme)
        
        # 2. Valores reales vs predichos
        ax2 = fig.add_subplot(gs[1, 0])
        self.plot_actual_vs_predicted(ax2, theme)
        
        # 3. Residuos vs Ajustados
        ax3 = fig.add_subplot(gs[1, 1])
        self.plot_residuals_vs_fitted(ax3, theme)
        
        # 4-5. Regresiones parciales (primeras 2 variables)
        for i in range(min(2, len(self.x_cols))):
            ax = fig.add_subplot(gs[2, i])
            self.plot_partial_regression(ax, theme, i)
        
        fig.suptitle(
            f'Análisis de Regresión Multivariable - R² = {self.model.rsquared:.4f}',
            fontsize=16,
            fontweight='bold',
            y=0.98
        )
        
        return fig

    def plot_actual_vs_predicted(self, ax, theme):
        """Gráfico de valores reales vs predichos"""
        y_true = self.model.model.endog
        y_pred = self.model.fittedvalues
        
        # Scatter
        scatter = ax.scatter(
            y_true, y_pred,
            alpha=0.6,
            s=80,
            c="#2797e1",
            edgecolors='white',
            linewidths=1.5
        )
        
        # Línea de referencia perfecta
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 
                'r--', linewidth=2.5, label='Predicción perfecta', zorder=1)
        
        # Configuración
        ax.set_xlabel('Valores Reales', fontsize=12, fontweight='bold')
        ax.set_ylabel('Valores Predichos', fontsize=12, fontweight='bold')
        ax.set_title('Valores Reales vs Predichos', fontsize=13, fontweight='bold', pad=10)
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3, linestyle='--')
        
        # R² en el gráfico
        r2 = self.model.rsquared
        textstr = f'R² = {r2:.4f}'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax.text(0.05, 0.95, textstr, transform=ax.transAxes,
                fontsize=11, verticalalignment='top', bbox=props, weight='bold')
        
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    def plot_correlation_matrix(self, ax, theme):
        """Matriz de correlación"""
        try:
            corr_data = self.df[self.x_cols + [self.y_col]].corr()
            
            sns.heatmap(
                corr_data,
                annot=True,
                fmt='.3f',
                cmap='RdBu_r',
                center=0,
                square=True,
                linewidths=2,
                cbar_kws={"shrink": 0.8},
                ax=ax,
                vmin=-1,
                vmax=1,
                annot_kws={'size': 8, 'weight': 'bold'}
            )
            
            ax.set_title('Matriz de Correlación', fontsize=13, fontweight='bold', pad=15)
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=9)
            ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)
        except Exception as e:
            ax.text(0.5, 0.5, f'Error: {str(e)}', ha='center', va='center')
            ax.axis('off')

    def plot_residuals_vs_fitted(self, ax, theme):
        """Residuos vs valores ajustados"""
        try:
            y_pred = self.model.fittedvalues
            residuals = self.model.resid
            
            scatter = ax.scatter(
                y_pred, residuals,
                alpha=0.6,
                s=60,
                c=np.abs(residuals),
                cmap='RdYlGn_r',
                edgecolors='black',
                linewidths=0.5
            )
            
            ax.axhline(y=0, color='red', linestyle='--', linewidth=2, label='y=0')
            
            # LOWESS smoothing
            from statsmodels.nonparametric.smoothers_lowess import lowess
            smoothed = lowess(residuals, y_pred, frac=0.3)
            ax.plot(smoothed[:, 0], smoothed[:, 1], 'b-', linewidth=2.5, alpha=0.8, label='Tendencia')
            
            ax.set_xlabel('Valores Ajustados', fontsize=11, fontweight='bold')
            ax.set_ylabel('Residuos', fontsize=11, fontweight='bold')
            ax.set_title('Residuos vs Valores Ajustados', fontsize=12, fontweight='bold', pad=10)
            ax.legend(loc='best')
            ax.grid(True, alpha=0.3, linestyle='--')
            
            plt.colorbar(scatter, ax=ax, label='|Residuo|')
            
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        except Exception as e:
            ax.text(0.5, 0.5, f'Error: {str(e)}', ha='center', va='center')
            ax.axis('off')

    def plot_partial_regression(self, ax, theme, var_index):
        """Gráfico de regresión parcial"""
        try:
            if var_index >= len(self.x_cols):
                ax.axis('off')
                return
            
            x_var = self.x_cols[var_index]
            other_vars = [v for v in self.x_cols if v != x_var]
            
            valid_data = self.df[[x_var] + other_vars + [self.y_col]].dropna()
            
            if len(valid_data) < 3:
                ax.text(0.5, 0.5, 'Datos insuficientes', ha='center', va='center')
                ax.axis('off')
                return
            
            if other_vars:
                y_model = sm.OLS(
                    valid_data[self.y_col],
                    sm.add_constant(valid_data[other_vars])
                ).fit()
                y_resid = y_model.resid
                
                x_model = sm.OLS(
                    valid_data[x_var],
                    sm.add_constant(valid_data[other_vars])
                ).fit()
                x_resid = x_model.resid
            else:
                y_resid = valid_data[self.y_col] - valid_data[self.y_col].mean()
                x_resid = valid_data[x_var] - valid_data[x_var].mean()
            
            ax.scatter(x_resid, y_resid, alpha=0.6, s=60, c='#3498db', 
                      edgecolors='white', linewidths=1)
            
            partial_model = sm.OLS(y_resid, sm.add_constant(x_resid)).fit()
            x_line = np.linspace(x_resid.min(), x_resid.max(), 100)
            y_line = partial_model.params[0] + partial_model.params[1] * x_line
            
            ax.plot(x_line, y_line, 'r-', linewidth=2.5, label='Regresión parcial')
            
            ax.set_xlabel(f'Residuos de {x_var}', fontsize=10, fontweight='bold')
            ax.set_ylabel(f'Residuos de {self.y_col}', fontsize=10, fontweight='bold')
            ax.set_title(f'Regresión Parcial: {x_var}', fontsize=11, fontweight='bold', pad=10)
            ax.legend(loc='best')
            ax.grid(True, alpha=0.3, linestyle='--')
            
            coef = partial_model.params[1]
            p_val = partial_model.pvalues[1]
            textstr = f'β = {coef:.4f}\np = {p_val:.4f}'
            props = dict(boxstyle='round', facecolor='wheat', alpha=0.7)
            ax.text(0.05, 0.95, textstr, transform=ax.transAxes,
                    fontsize=9, verticalalignment='top', bbox=props)
            
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        except Exception as e:
            ax.text(0.5, 0.5, f'Error: {str(e)}', ha='center', va='center', fontsize=8)
            ax.axis('off')

    def update_diagnostics(self):
        """Actualiza los gráficos de diagnóstico"""
        if self.model is None:
            for widget in self.diagnostics_container.winfo_children():
                widget.destroy()
            
            msg_label = ttk.Label(
                self.diagnostics_container,
                text="⚠️ No hay modelo calculado",
                font=('Segoe UI', self.scale(14)),
                justify=tk.CENTER
            )
            msg_label.pack(expand=True)
            return
        
        for widget in self.diagnostics_container.winfo_children():
            widget.destroy()
        
        theme = self.themes[self.current_theme]
        
        try:
            fig = Figure(figsize=(14, 10), dpi=100)
            fig.patch.set_facecolor(theme['plot_bg'])
            
            gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3,
                         left=0.08, right=0.95, top=0.93, bottom=0.08)
            
            ax1 = fig.add_subplot(gs[0, 0])
            self.plot_diagnostic_residuals_fitted(ax1, theme)
            
            ax2 = fig.add_subplot(gs[0, 1])
            self.plot_diagnostic_qq(ax2, theme)
            
            ax3 = fig.add_subplot(gs[1, 0])
            self.plot_scale_location(ax3, theme)
            
            ax4 = fig.add_subplot(gs[1, 1])
            self.plot_residuals_leverage(ax4, theme)
            
            fig.suptitle(
                'Diagnósticos del Modelo',
                fontsize=16,
                fontweight='bold',
                y=0.98
            )
            
            canvas = FigureCanvasTkAgg(fig, self.diagnostics_container)
            canvas.draw()
            canvas.get_tk_widget().pack(expand=True, fill=tk.BOTH)
            
            self.notebook.select(4)
        except Exception as e:
            messagebox.showerror("Error", f"Error en diagnósticos:\n{str(e)}")
            import traceback
            traceback.print_exc()

    def plot_diagnostic_residuals_fitted(self, ax, theme):
        """Diagnóstico: Residuos vs Ajustados"""
        try:
            y_pred = self.model.fittedvalues
            residuals = self.model.resid
            std_resid = residuals / np.std(residuals)
            
            scatter = ax.scatter(y_pred, std_resid, alpha=0.6, s=60,
                               c=np.abs(std_resid), cmap='YlOrRd',
                               edgecolors='black', linewidths=0.5)
            
            ax.axhline(y=0, color='red', linestyle='--', linewidth=2, label='y=0')
            ax.axhline(y=2, color='orange', linestyle=':', linewidth=1.5, alpha=0.7, label='±2σ')
            ax.axhline(y=-2, color='orange', linestyle=':', linewidth=1.5, alpha=0.7)
            
            from statsmodels.nonparametric.smoothers_lowess import lowess
            smoothed = lowess(std_resid, y_pred, frac=0.3)
            ax.plot(smoothed[:, 0], smoothed[:, 1], 'b-', linewidth=2.5, alpha=0.8, label='Tendencia')
            
            outliers = np.abs(std_resid) > 2
            if outliers.any():
                ax.scatter(y_pred[outliers], std_resid[outliers], 
                          s=100, facecolors='none', edgecolors='red',
                          linewidths=2, label='Outliers')
            
            ax.set_xlabel('Valores Ajustados', fontsize=11, fontweight='bold')
            ax.set_ylabel('Residuos Estandarizados', fontsize=11, fontweight='bold')
            ax.set_title('1. Residuos vs Ajustados', fontsize=12, fontweight='bold', pad=10)
            ax.legend(loc='best', fontsize=9)
            ax.grid(True, alpha=0.3, linestyle='--')
            
            plt.colorbar(scatter, ax=ax, label='|Residuo Std|')
            
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        except Exception as e:
            ax.text(0.5, 0.5, f'Error: {str(e)}', ha='center', va='center')
            ax.axis('off')

    def plot_diagnostic_qq(self, ax, theme):
        """Q-Q Plot de diagnóstico"""
        try:
            residuals = self.model.resid
            
            sm.qqplot(residuals, line='s', ax=ax, 
                     markerfacecolor='#3498db',
                     markeredgecolor='white',
                     markersize=8,
                     alpha=0.7)
            
            ax.get_lines()[0].set_color('#e74c3c')
            ax.get_lines()[0].set_linewidth(2.5)
            ax.get_lines()[0].set_linestyle('--')
            
            from scipy import stats
            _, p_value = stats.shapiro(residuals)
            
            if p_value > 0.05:
                result_text = f'✓ Normalidad\np = {p_value:.4f}'
                color = 'lightgreen'
            else:
                result_text = f'✗ No normalidad\np = {p_value:.4f}'
                color = 'lightcoral'
            
            props = dict(boxstyle='round', facecolor=color, alpha=0.8)
            ax.text(0.05, 0.95, result_text, transform=ax.transAxes,
                    fontsize=9, verticalalignment='top', bbox=props, weight='bold')
            
            ax.set_title('2. Q-Q Plot (Normalidad)', fontsize=12, fontweight='bold', pad=10)
            ax.set_xlabel('Cuantiles Teóricos', fontsize=11, fontweight='bold')
            ax.set_ylabel('Cuantiles Muestrales', fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.3, linestyle='--')
            
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        except Exception as e:
            ax.text(0.5, 0.5, f'Error: {str(e)}', ha='center', va='center')
            ax.axis('off')

    def plot_scale_location(self, ax, theme):
        """Scale-Location (Homocedasticidad)"""
        try:
            y_pred = self.model.fittedvalues
            residuals = self.model.resid
            std_resid = np.sqrt(np.abs(residuals / residuals.std()))
            
            scatter = ax.scatter(y_pred, std_resid, alpha=0.6, s=60,
                               c=std_resid, cmap='plasma',
                               edgecolors='black', linewidths=0.5)
            
            from statsmodels.nonparametric.smoothers_lowess import lowess
            smoothed = lowess(std_resid, y_pred, frac=0.3)
            ax.plot(smoothed[:, 0], smoothed[:, 1], 'r-', linewidth=2.5, alpha=0.8, label='Tendencia')
            
            mean_std = np.mean(std_resid)
            ax.axhline(y=mean_std, color='blue', linestyle='--', linewidth=2, alpha=0.5, 
                      label=f'Media = {mean_std:.2f}')
            
            ax.set_xlabel('Valores Ajustados', fontsize=11, fontweight='bold')
            ax.set_ylabel('√|Residuos Estandarizados|', fontsize=11, fontweight='bold')
            ax.set_title('3. Scale-Location', fontsize=12, fontweight='bold', pad=10)
            ax.legend(loc='best', fontsize=9)
            ax.grid(True, alpha=0.3, linestyle='--')
            
            plt.colorbar(scatter, ax=ax, label='√|Residuo Std|')
            
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        except Exception as e:
            ax.text(0.5, 0.5, f'Error: {str(e)}', ha='center', va='center')
            ax.axis('off')

    def plot_residuals_leverage(self, ax, theme):
        """Residuos vs Leverage (Puntos influyentes)"""
        try:
            influence = self.model.get_influence()
            leverage = influence.hat_matrix_diag
            std_resid = influence.resid_studentized_internal
            cooks_d = influence.cooks_distance[0]
            
            scatter = ax.scatter(leverage, std_resid, alpha=0.6, s=80,
                               c=cooks_d, cmap='Reds',
                               edgecolors='black', linewidths=0.5)
            
            ax.axhline(y=0, color='gray', linestyle='--', linewidth=1.5, alpha=0.7)
            
            x_range = np.linspace(leverage.min(), max(leverage.max(), 0.1), 100)
            for d in [0.5, 1.0]:
                y_pos = np.sqrt(d * len(leverage) * (1 - x_range) / x_range)
                y_neg = -y_pos
                ax.plot(x_range, y_pos, 'r--', linewidth=1.5, alpha=0.5)
                ax.plot(x_range, y_neg, 'r--', linewidth=1.5, alpha=0.5)
            
            influential = cooks_d > 4 / len(leverage)
            if influential.any():
                ax.scatter(leverage[influential], std_resid[influential],
                          s=150, facecolors='none', edgecolors='red',
                          linewidths=3, label='Puntos influyentes', zorder=5)
            
            ax.set_xlabel('Leverage', fontsize=11, fontweight='bold')
            ax.set_ylabel('Residuos Studentizados', fontsize=11, fontweight='bold')
            ax.set_title('4. Residuos vs Leverage', fontsize=12, fontweight='bold', pad=10)
            ax.grid(True, alpha=0.3, linestyle='--')
            
            if influential.any():
                ax.legend(loc='best', fontsize=9)
            
            plt.colorbar(scatter, ax=ax, label="Cook's Distance")
            
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        except Exception as e:
            ax.text(0.5, 0.5, f'Error: {str(e)}', ha='center', va='center')
            ax.axis('off')

    # ==================== PREDICCIÓN ====================

    def open_prediction_dialog(self):
        """Abre el diálogo de predicción"""
        if self.model is None:
            messagebox.showwarning(
                "Sin modelo",
                "Debe calcular la regresión antes de hacer predicciones."
            )
            return
        
        dialog = tk.Toplevel(self.root)
        dialog.title("🔮 Predictor de Valores")
        dialog.transient(self.root)
        dialog.grab_set()
        
        dialog.geometry(f"{self.scale(500)}x{self.scale(600)}")
        
        main_frame = ttk.Frame(dialog, padding=20)
        main_frame.pack(expand=True, fill=tk.BOTH)
        
        ttk.Label(
            main_frame,
            text="Ingrese los valores de las variables:",
            font=('Segoe UI', self.scale(11), 'bold')
        ).pack(pady=(0, 15))
        
        # Canvas con scroll para las entradas
        canvas = tk.Canvas(main_frame, height=self.scale(300))
        scrollbar = ttk.Scrollbar(main_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        entries = {}
        
        for i, x_col in enumerate(self.x_cols):
            row_frame = ttk.Frame(scrollable_frame)
            row_frame.pack(fill=tk.X, pady=5, padx=10)
            
            ttk.Label(
                row_frame,
                text=f"{x_col}:",
                width=15
            ).pack(side=tk.LEFT, padx=5)
            
            var = tk.StringVar(value="")
            entry = ttk.Entry(row_frame, textvariable=var, font=('Segoe UI', self.scale(10)))
            entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
            entries[x_col] = var
            
            if i == 0:
                entry.focus()
        
        # Frame de resultado
        result_frame = ttk.LabelFrame(main_frame, text="Resultado", padding=10)
        result_frame.pack(fill=tk.X, pady=10)
        
        result_var = tk.StringVar(value="Esperando predicción...")
        result_label = ttk.Label(
            result_frame,
            textvariable=result_var,
            font=('Segoe UI', self.scale(11)),
            foreground=self.themes[self.current_theme]['primary']
        )
        result_label.pack()
        
        def do_predict():
            try:
                x_vals = []
                for x_col in self.x_cols:
                    val_str = entries[x_col].get().strip()
                    if not val_str:
                        raise ValueError(f"Falta valor para {x_col}")
                    x_vals.append(float(val_str))
                
                X_pred = pd.DataFrame([x_vals], columns=self.x_cols)
                X_pred = sm.add_constant(X_pred)
                
                y_pred = float(self.model.predict(X_pred)[0])
                
                pred_obj = self.model.get_prediction(X_pred)
                pred_summary = pred_obj.summary_frame(alpha=0.05)
                
                lower = pred_summary['obs_ci_lower'].iloc[0]
                upper = pred_summary['obs_ci_upper'].iloc[0]
                
                result_text = (
                    f"{self.y_col} = {y_pred:.4f}\n"
                    f"IC 95%: [{lower:.4f}, {upper:.4f}]"
                )
                result_var.set(result_text)
                
                record = {col: val for col, val in zip(self.x_cols, x_vals)}
                record['Y_pred'] = y_pred
                record['CI_lower'] = lower
                record['CI_upper'] = upper
                self.prediction_history.append(record)
                
            except ValueError as e:
                messagebox.showerror("Error de Entrada", str(e))
            except Exception as e:
                messagebox.showerror("Error", f"Error en predicción:\n{str(e)}")
        
        btn_frame = ttk.Frame(main_frame)
        btn_frame.pack(pady=10)
        
        ttk.Button(
            btn_frame,
            text="Cancelar",
            command=dialog.destroy
        ).pack(side=tk.LEFT, padx=5)
        
        ttk.Button(
            btn_frame,
            text="Predecir",
            command=do_predict,
            style='Primary.TButton'
        ).pack(side=tk.LEFT, padx=5)
        
        ttk.Button(
            btn_frame,
            text="Limpiar",
            command=lambda: [var.set("") for var in entries.values()],
            style='Secondary.TButton'
        ).pack(side=tk.LEFT, padx=5)

    # ==================== OPERACIONES DE TABLA ====================

    def add_row(self):
        """Agrega una fila al DataFrame"""
        new_row = {col: np.nan for col in self.df.columns}
        self.df = pd.concat([self.df, pd.DataFrame([new_row])], ignore_index=True)
        self.refresh_data()

    def remove_row(self):
        """Elimina la última fila"""
        if len(self.df) > 0:
            self.df = self.df.iloc[:-1].reset_index(drop=True)
            self.refresh_data()

    def refresh_data(self):
        """Refresca la visualización de datos"""
        try:
            if self.table and hasattr(self.table, 'model'):
                self.table.model.df = self.df.copy()
                self.table.redraw()
            
            if hasattr(self, 'var_selector'):
                numeric_cols = [col for col in self.df.columns 
                              if pd.api.types.is_numeric_dtype(self.df[col])]
                self.var_selector['values'] = numeric_cols
                
        except Exception as e:
            print(f"Error al refrescar datos: {e}")

    # ==================== IMPORTAR/EXPORTAR ====================

    def import_csv(self):
        """Importa datos desde CSV"""
        file_path = filedialog.askopenfilename(
            title="Seleccionar archivo CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        
        if not file_path:
            return
        
        try:
            new_df = None
            for encoding in ['utf-8', 'latin1', 'cp1252', 'iso-8859-1']:
                try:
                    new_df = pd.read_csv(file_path, encoding=encoding)
                    break
                except:
                    continue
            
            if new_df is None:
                raise ValueError("No se pudo leer el archivo")
            
            if new_df.empty or len(new_df.columns) == 0:
                raise ValueError("El archivo CSV está vacío")
            
            self.adapt_imported_data(new_df)
                
        except Exception as e:
            messagebox.showerror("Error de Importación", f"Error:\n{str(e)}")

    def adapt_imported_data(self, new_df):
        """Adapta datos importados"""
        required_cols = self.x_cols + [self.y_col]
        
        # Verificación corregida: el CSV debe tener AL MENOS tantas columnas como necesitamos
        if len(new_df.columns) < len(required_cols):
            messagebox.showerror(
                "Error",
                f"El archivo debe tener al menos {len(required_cols)} columnas.\n"
                f"Su archivo tiene {len(new_df.columns)} columnas.\n\n"
                f"Columnas necesarias: {len(self.x_cols)} variables X + 1 variable Y = {len(required_cols)} total"
            )
            return
        
        # Verificar si el CSV ya tiene exactamente las columnas que necesitamos
        csv_cols_lower = [col.lower().strip() for col in new_df.columns]
        required_cols_lower = [col.lower().strip() for col in required_cols]
        
        # Si hay coincidencia exacta, importar directamente
        exact_match = all(req.lower() in csv_cols_lower for req in required_cols)
        
        if exact_match and len(new_df.columns) == len(required_cols):
            # Mapeo automático
            new_data = {}
            for req_col in required_cols:
                # Buscar la columna que coincide (ignorando mayúsculas/minúsculas)
                for csv_col in new_df.columns:
                    if csv_col.lower().strip() == req_col.lower().strip():
                        new_data[req_col] = pd.to_numeric(new_df[csv_col], errors='coerce')
                        break
            
            self.df = pd.DataFrame(new_data)
            self.refresh_data()
            
            messagebox.showinfo(
                "Importación Exitosa",
                f"✅ Datos importados automáticamente\n\n"
                f"Observaciones: {len(self.df)}\n"
                f"Variables: {len(required_cols)}"
            )
            return
        
        # Si no hay coincidencia exacta, mostrar diálogo de mapeo
        dialog = tk.Toplevel(self.root)
        dialog.title("Mapear Columnas del CSV")
        dialog.transient(self.root)
        dialog.grab_set()
        
        dialog.geometry(f"{self.scale(600)}x{self.scale(600)}")
        
        main_frame = ttk.Frame(dialog, padding=20)
        main_frame.pack(expand=True, fill=tk.BOTH)
        
        # Información del archivo
        info_frame = ttk.LabelFrame(main_frame, text="Información del Archivo", padding=10)
        info_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(
            info_frame,
            text=f"📊 Columnas en CSV: {len(new_df.columns)}\n"
                 f"📋 Filas: {len(new_df)}\n"
                 f"🎯 Columnas necesarias: {len(required_cols)}",
            font=('Segoe UI', self.scale(10))
        ).pack(anchor='w')
        
        ttk.Label(
            main_frame,
            text="Mapee cada variable del modelo a una columna del CSV:",
            font=('Segoe UI', self.scale(11), 'bold')
        ).pack(pady=(10, 15))
        
        # Canvas con scroll para el mapeo
        canvas_frame = ttk.Frame(main_frame)
        canvas_frame.pack(fill=tk.BOTH, expand=True)
        
        canvas = tk.Canvas(canvas_frame, height=self.scale(350))
        scrollbar = ttk.Scrollbar(canvas_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        mappings = {}
        csv_columns_list = list(new_df.columns)
        
        for i, req_col in enumerate(required_cols):
            row_frame = ttk.Frame(scrollable_frame)
            row_frame.pack(fill=tk.X, pady=5, padx=10)
            
            # Etiqueta de la variable requerida
            label_text = f"{req_col}:" if req_col != self.y_col else f"{req_col} (Dependiente):"
            ttk.Label(
                row_frame, 
                text=label_text, 
                width=25,
                font=('Segoe UI', self.scale(9), 'bold' if req_col == self.y_col else 'normal')
            ).pack(side=tk.LEFT, padx=5)
            
            # Intentar encontrar una columna similar en el CSV
            default_value = csv_columns_list[min(i, len(csv_columns_list)-1)]
            
            # Buscar coincidencia por nombre similar
            for csv_col in csv_columns_list:
                if csv_col.lower().strip() == req_col.lower().strip():
                    default_value = csv_col
                    break
                elif req_col.lower() in csv_col.lower() or csv_col.lower() in req_col.lower():
                    default_value = csv_col
                    break
            
            var = tk.StringVar(value=default_value)
            combo = ttk.Combobox(
                row_frame,
                textvariable=var,
                values=csv_columns_list,
                state='readonly',
                width=30
            )
            combo.pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)
            mappings[req_col] = var
        
        def apply_mapping():
            selected_cols = [mappings[c].get() for c in required_cols]
            
            # Verificar que no haya columnas duplicadas
            if len(selected_cols) != len(set(selected_cols)):
                messagebox.showwarning(
                    "⚠️ Advertencia",
                    "No puede mapear múltiples variables a la misma columna del CSV.\n\n"
                    "Cada variable del modelo debe corresponder a una columna diferente."
                )
                return
            
            # Crear nuevo DataFrame con los datos mapeados
            new_data = {}
            for req_col in required_cols:
                csv_col = mappings[req_col].get()
                new_data[req_col] = pd.to_numeric(new_df[csv_col], errors='coerce')
            
            self.df = pd.DataFrame(new_data)
            
            dialog.destroy()
            self.refresh_data()
            
            # Contar valores válidos
            valid_rows = len(self.df.dropna())
            total_rows = len(self.df)
            
            messagebox.showinfo(
                "✅ Importación Exitosa",
                f"Datos importados correctamente\n\n"
                f"📊 Total de filas: {total_rows}\n"
                f"✓ Filas válidas (sin NaN): {valid_rows}\n"
                f"⚠️ Filas con NaN: {total_rows - valid_rows}\n\n"
                f"Use 'Limpiar NaN' para eliminar filas incompletas."
            )
        
        # Botones
        btn_frame = ttk.Frame(main_frame)
        btn_frame.pack(pady=15)
        
        ttk.Button(
            btn_frame, 
            text="❌ Cancelar", 
            command=dialog.destroy
        ).pack(side=tk.LEFT, padx=5)
        
        ttk.Button(
            btn_frame, 
            text="✅ Importar Datos", 
            command=apply_mapping, 
            style='Primary.TButton'
        ).pack(side=tk.LEFT, padx=5)

    def export_csv(self):
        """Exporta los datos a CSV"""
        if self.df.empty:
            messagebox.showwarning("Sin datos", "No hay datos para exportar")
            return
        
        file_path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        
        if not file_path:
            return
        
        try:
            self.df.to_csv(file_path, index=False, float_format="%.8g")
            messagebox.showinfo("Éxito", f"Datos exportados correctamente a:\n{file_path}")
        except Exception as e:
            messagebox.showerror("Error", f"Error al exportar:\n{str(e)}")

    def export_results(self):
        """Exporta los resultados del análisis"""
        if self.model is None:
            messagebox.showwarning("Sin resultados", "Calcule la regresión primero")
            return
        
        file_path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")]
        )
        
        if not file_path:
            return
        
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write("=" * 80 + "\n")
                f.write("ANÁLISIS DE REGRESIÓN MULTIVARIABLE - RESULTADOS COMPLETOS\n")
                f.write("=" * 80 + "\n\n")
                
                f.write("ESTADÍSTICAS DESCRIPTIVAS\n")
                f.write("-" * 80 + "\n")
                for item in self.stats_table.get_children():
                    values = self.stats_table.item(item)['values']
                    f.write(str(values) + "\n")
                f.write("\n")
                
                f.write("RESULTADOS DE REGRESIÓN\n")
                f.write("-" * 80 + "\n")
                f.write(self.results_text.get(1.0, tk.END))
                f.write("\n")
                
                if self.prediction_history:
                    f.write("PREDICCIONES REALIZADAS\n")
                    f.write("-" * 80 + "\n")
                    for i, pred in enumerate(self.prediction_history, 1):
                        f.write(f"\nPredicción {i}:\n")
                        for key, value in pred.items():
                            f.write(f"  {key}: {value:.4f}\n")
                
                f.write("\n" + "=" * 80 + "\n")
            
            messagebox.showinfo("Éxito", f"Resultados exportados correctamente")
            
        except Exception as e:
            messagebox.showerror("Error", f"Error al exportar:\n{str(e)}")

    # ==================== UTILIDADES ====================

    def toggle_theme(self, theme_name):
        """Cambia el tema de la aplicación"""
        self.current_theme = theme_name
        theme = self.themes[self.current_theme]
        
        self.root.configure(bg=theme['bg'])
        self.update_styles()
        
        if self.table:
            self.apply_table_theme()
        
        if self.model is not None:
            self.update_graphs()
            self.update_diagnostics()

    def reset_analysis(self):
        """Reinicia el análisis"""
        if self.model is not None or not self.df.empty:
            if not messagebox.askyesno(
                "Confirmar",
                "¿Desea iniciar un nuevo análisis? Se perderán los datos actuales."
            ):
                return
        
        self.df = pd.DataFrame()
        self.model = None
        self.prediction_history = []
        
        self.create_welcome_screen()

    def clear_widgets(self):
        """Limpia todos los widgets"""
        widgets_to_clear = [self.table, self.notebook, self.graph_canvas, self.toolbar_frame]
        
        for widget in widgets_to_clear:
            if widget:
                try:
                    widget.destroy()
                except:
                    pass
        
        self.table = None
        self.notebook = None
        self.graph_canvas = None
        self.toolbar_frame = None
        
        for widget in self.root.winfo_children():
            if not isinstance(widget, tk.Menu):
                try:
                    widget.destroy()
                except:
                    pass

    def show_quick_guide(self):
        """Muestra la guía rápida"""
        guide_text = """
GUÍA RÁPIDA - ANALIZADOR DE REGRESIÓN MULTIVARIABLE

VARIABLES DEL MODELO:
  Independientes (X):
  • Temperatura, Altitud, Presión, Inclinación
  • CO2, CH4, NH3, H2S, PM2.5
  
  Dependiente (Y):
  • Variable_Respuesta

PASOS PARA EL ANÁLISIS:

1. INGRESO DE DATOS
   • Manual: Edite directamente en la tabla
   • CSV: Archivo > Importar CSV
   • Use ➕ Agregar Fila / ➖ Eliminar Fila

2. CÁLCULO DEL MODELO
   • Presione el BOTÓN DORADO grande:
     "⚙️ CALCULAR REGRESIÓN"
   • El botón está en la barra inferior ROJA

3. REVISIÓN DE RESULTADOS
   • 📊 Resultados: Coeficientes, R², estadísticas
   • 📈 Gráficos: Correlaciones, regresiones parciales
   • 📉 Distribución: Histogramas de variables
   • 🔍 Diagnósticos: Validación del modelo

4. PREDICCIÓN
   • Use 🔮 PREDECIR para estimar valores
   • Ingrese valores de todas las X
   • Obtenga Y con intervalo de confianza

5. EXPORTACIÓN
   • 💾 Exportar CSV: Guarda datos
   • 📄 EXPORTAR TODO: Reporte completo

INTERPRETACIÓN DE GRÁFICOS:
  • Matriz de Correlación: Relaciones entre variables
  • Regresión Parcial: Efecto individual de cada X
  • Q-Q Plot: Verificación de normalidad
  • Residuos vs Ajustados: Homocedasticidad

¡Cargue datos de ejemplo desde Ayuda > Cargar Ejemplo!
        """
        
        dialog = tk.Toplevel(self.root)
        dialog.title("📖 Guía Rápida")
        dialog.geometry(f"{self.scale(700)}x{self.scale(600)}")
        
        text_widget = tk.Text(dialog, wrap=tk.WORD, font=('Consolas', self.scale(9)))
        scrollbar = ttk.Scrollbar(dialog, command=text_widget.yview)
        text_widget.configure(yscrollcommand=scrollbar.set)
        
        text_widget.pack(side=tk.LEFT, expand=True, fill=tk.BOTH, padx=10, pady=10)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y, pady=10)
        
        text_widget.insert(1.0, guide_text)
        text_widget.configure(state='disabled')

    def show_about(self):
        """Muestra información sobre la aplicación"""
        about_text = """
Analizador de Regresión Multivariable
Versión 3.0 - Edición Especializada

Aplicación diseñada para análisis de regresión lineal
múltiple con variables ambientales y de calidad del aire.

Variables soportadas:
• Temperatura, Altitud, Presión, Inclinación
• CO2, CH4, NH3, H2S, PM2.5

Características:
• Regresión Lineal Múltiple
• Visualizaciones avanzadas
• Análisis estadístico completo
• Diagnósticos de modelo (VIF, Cook's D)
• Predicciones con intervalos de confianza
• Importación/Exportación CSV
• Temas claro/oscuro

Desarrollado con:
Python, tkinter, pandas, numpy, statsmodels,
matplotlib, seaborn, scikit-learn

© 2024 - Análisis Estadístico Avanzado
        """
        messagebox.showinfo("Acerca de", about_text)

    def load_quick_example(self):
        """Carga datos de ejemplo"""
        try:
            np.random.seed(42)
            n_samples = 50
            
            # Generar datos de ejemplo realistas
            example_data = {
                'Temperatura': np.random.normal(25, 5, n_samples),
                'Altitud': np.random.normal(1500, 300, n_samples),
                'Presión': np.random.normal(101.3, 2, n_samples),
                'Inclinación': np.random.normal(15, 5, n_samples),
                'CO2': np.random.normal(400, 50, n_samples),
                'CH4': np.random.normal(1.8, 0.3, n_samples),
                'NH3': np.random.normal(50, 10, n_samples),
                'H2S': np.random.normal(20, 5, n_samples),
                'PM2.5': np.random.normal(35, 15, n_samples)
            }
            
            # Variable respuesta como combinación lineal con ruido
            y = (0.5 * example_data['Temperatura'] + 
                 0.002 * example_data['Altitud'] -
                 0.3 * example_data['Presión'] +
                 0.1 * example_data['Inclinación'] +
                 0.05 * example_data['CO2'] +
                 2.0 * example_data['CH4'] -
                 0.02 * example_data['NH3'] +
                 0.15 * example_data['H2S'] +
                 0.3 * example_data['PM2.5'] +
                 np.random.normal(0, 5, n_samples) + 100)
            
            example_data[self.y_col] = y
            
            self.df = pd.DataFrame(example_data)
            self.refresh_data()
            
            messagebox.showinfo(
                "Ejemplo Cargado",
                f"Se cargaron {len(self.df)} observaciones de ejemplo.\n\n"
                f"Variables: {len(self.x_cols)} independientes\n\n"
                f"Use el botón dorado '⚙️ CALCULAR REGRESIÓN'\n"
                f"en la barra inferior para analizar los datos."
            )
            
        except Exception as e:
            messagebox.showerror("Error", f"Error al cargar ejemplo:\n{str(e)}")


# ==================== PUNTO DE ENTRADA ====================

def main():
    """Función principal"""
    try:
        root = tk.Tk()
        
        # Configurar ícono si está disponible
        try:
            root.iconbitmap('icon.ico')
        except:
            pass
        
        # Crear aplicación
        app = RegressionAnalyzerPro(root)
        
        # Centrar ventana
        root.update_idletasks()
        width = root.winfo_width()
        height = root.winfo_height()
        x = (root.winfo_screenwidth() // 2) - (width // 2)
        y = (root.winfo_screenheight() // 2) - (height // 2)
        root.geometry(f'{width}x{height}+{x}+{y}')
        
        # Iniciar loop
        root.mainloop()
        
    except Exception as e:
        print(f"Error fatal: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()