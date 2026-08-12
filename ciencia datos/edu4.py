import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import csv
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
    Analizador de Regresión Profesional
    
    Características:
    - Regresión Simple y Múltiple
    - Importación/Exportación CSV robusta
    - Visualizaciones avanzadas
    - Análisis estadístico completo
    - Predicciones interactivas
    - Temas claro/oscuro
    """

    def __init__(self, root):
        self.root = root
        self.initialize_variables()
        self.setup_ui()
        self.create_welcome_screen()

    # ==================== INICIALIZACIÓN ====================
    
    def initialize_variables(self):
        """Inicializa todas las variables de instancia"""
        # Datos
        self.df = pd.DataFrame()
        self.x_cols = []
        self.y_col = 'Y'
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
        self.toolbar_frame = None  # NUEVO: referencia al toolbar
        
        # Estado
        self.current_mode = None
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
        self.root.title("📊 Advanced Regression Analyzer Pro")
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
        
        # Estilos base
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
        
        # Botones con colores más visibles
        self.style.configure('Primary.TButton',
            background=theme['primary'],
            foreground='white',
            font=('Segoe UI', self.scale(10), 'bold'),
            padding=(10, 5)
        )
        self.style.map('Primary.TButton',
            background=[('active', '#1a4d8f')]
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
        self.style.map('Accent.TButton',
            background=[('active', '#cc5555')]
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
            text="📊 Regression Analyzer Pro",
            font=('Segoe UI', self.scale(28), 'bold'),
            foreground=theme['primary']
        )
        title.pack()
        
        subtitle = ttk.Label(
            header_frame,
            text="Análisis de Regresión Simple y Múltiple con Visualizaciones Avanzadas",
            font=('Segoe UI', self.scale(12)),
            foreground=theme['fg']
        )
        subtitle.pack(pady=self.scale(5))

        # Cards
        card_container = ttk.Frame(main_frame)
        card_container.pack(expand=True, fill=tk.BOTH, pady=self.scale(20))
        
        # Card Regresión Simple
        self.create_mode_card(
            card_container,
            "📉 Regresión Simple",
            "Análisis con una variable independiente (X) y una dependiente (Y)",
            "• Gráfico de dispersión\n• Línea de regresión\n• Ecuación del modelo\n• R² y métricas",
            'simple',
            0
        )
        
        # Card Regresión Múltiple
        self.create_mode_card(
            card_container,
            "📊 Regresión Múltiple",
            "Análisis con múltiples variables independientes y una dependiente",
            "• Gráficos 3D\n• Matriz de correlación\n• Regresión parcial\n• VIF y multicolinealidad",
            'multi',
            1
        )
        
        card_container.columnconfigure(0, weight=1)
        card_container.columnconfigure(1, weight=1)

    def create_mode_card(self, parent, title, description, features, mode, column):
        """Crea una tarjeta de selección de modo"""
        theme = self.themes[self.current_theme]
        
        card = tk.Frame(
            parent,
            bg=theme['card_bg'],
            relief='raised',
            borderwidth=2
        )
        card.grid(row=0, column=column, padx=self.scale(15), sticky='nsew')
        
        # Título
        title_label = tk.Label(
            card,
            text=title,
            font=('Segoe UI', self.scale(16), 'bold'),
            bg=theme['card_bg'],
            fg=theme['primary']
        )
        title_label.pack(pady=self.scale(15))
        
        # Descripción
        desc_label = tk.Label(
            card,
            text=description,
            font=('Segoe UI', self.scale(10)),
            bg=theme['card_bg'],
            fg=theme['fg'],
            wraplength=self.scale(250),
            justify=tk.LEFT
        )
        desc_label.pack(padx=self.scale(20), pady=self.scale(10))
        
        # Características
        features_label = tk.Label(
            card,
            text=features,
            font=('Segoe UI', self.scale(9)),
            bg=theme['card_bg'],
            fg=theme['fg'],
            justify=tk.LEFT
        )
        features_label.pack(padx=self.scale(20), pady=self.scale(10))
        
        # Botón
        btn = ttk.Button(
            card,
            text="Seleccionar",
            command=lambda: self.handle_mode_selection(mode),
            style='Primary.TButton'
        )
        btn.pack(fill=tk.X, padx=self.scale(20), pady=self.scale(20))

    def handle_mode_selection(self, mode):
        """Maneja la selección del modo de análisis"""
        if mode == 'multi':
            self.prompt_multi_vars()
        else:
            self.x_cols = ['X']
            self.initialize_dataframe()
            self.setup_workspace('simple')

    def prompt_multi_vars(self):
        """Solicita el número de variables para regresión múltiple"""
        dialog = tk.Toplevel(self.root)
        dialog.title("Configuración de Regresión Múltiple")
        dialog.transient(self.root)
        dialog.grab_set()
        
        # Centrar diálogo
        dialog.geometry(f"{self.scale(400)}x{self.scale(200)}")
        
        content_frame = ttk.Frame(dialog, padding=20)
        content_frame.pack(expand=True, fill=tk.BOTH)
        
        ttk.Label(
            content_frame,
            text="¿Cuántas variables independientes desea analizar?",
            font=('Segoe UI', self.scale(11))
        ).pack(pady=self.scale(10))
        
        var_frame = ttk.Frame(content_frame)
        var_frame.pack(pady=self.scale(15))
        
        ttk.Label(var_frame, text="Número de variables (X):").pack(side=tk.LEFT, padx=5)
        
        self.num_vars = tk.IntVar(value=2)
        spinbox = ttk.Spinbox(
            var_frame,
            from_=2,
            to=10,
            textvariable=self.num_vars,
            width=10,
            font=('Segoe UI', self.scale(11))
        )
        spinbox.pack(side=tk.LEFT, padx=5)
        
        btn_frame = ttk.Frame(content_frame)
        btn_frame.pack(pady=self.scale(15))
        
        ttk.Button(
            btn_frame,
            text="Cancelar",
            command=dialog.destroy
        ).pack(side=tk.LEFT, padx=5)
        
        ttk.Button(
            btn_frame,
            text="Aceptar",
            command=lambda: self.handle_multi_config(dialog),
            style='Primary.TButton'
        ).pack(side=tk.LEFT, padx=5)

    def handle_multi_config(self, dialog):
        """Maneja la configuración de variables múltiples"""
        try:
            num_vars = int(self.num_vars.get())
            if num_vars < 2:
                raise ValueError("Debe tener al menos 2 variables independientes")
            
            self.x_cols = [f'X{i+1}' for i in range(num_vars)]
            self.initialize_dataframe()
            dialog.destroy()
            self.setup_workspace('multi')
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def initialize_dataframe(self):
        """Inicializa el DataFrame con las columnas necesarias"""
        cols = self.x_cols + [self.y_col]
        self.df = pd.DataFrame(columns=cols)
        # Agregar filas vacías iniciales
        empty_rows = pd.DataFrame([[np.nan] * len(cols)] * 5, columns=cols)
        self.df = pd.concat([self.df, empty_rows], ignore_index=True)

    # ==================== WORKSPACE ====================

    def setup_workspace(self, mode):
        """Configura el espacio de trabajo según el modo"""
        self.current_mode = mode
        self.clear_widgets()
        
        # Crear notebook PRIMERO
        self.create_notebook()
        
        # Crear toolbar DESPUÉS (para que quede abajo)
        self.create_bottom_toolbar()
        
        # Forzar actualización
        self.root.update_idletasks()
        
        # Mensaje de bienvenida
        messagebox.showinfo(
            "🎯 Workspace Configurado",
            f"Modo: {'Regresión Simple' if mode == 'simple' else 'Regresión Múltiple'}\n\n"
            f"📋 Ingrese datos en la pestaña 'Datos'\n"
            f"⚙️ Use el BOTÓN DORADO grande abajo para calcular regresión\n"
            f"📊 Vea resultados en las pestañas superiores"
        )

    def create_notebook(self):
        """Crea el notebook con todas las pestañas"""
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(
            expand=True,
            fill=tk.BOTH,
            padx=self.scale(10),
            pady=(self.scale(10), 0)  # Sin padding inferior para el toolbar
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
        
        # Botones de gestión de datos
        btn_config = [
            ("➕ Agregar Fila", self.add_row, 'Success.TButton'),
            ("➖ Eliminar Fila", self.remove_row, 'Secondary.TButton'),
        ]
        
        if self.current_mode == 'multi':
            btn_config.extend([
                ("📑 Agregar Columna", self.add_column, 'Success.TButton'),
                ("🗑 Eliminar Columna", self.remove_column, 'Secondary.TButton'),
            ])
        
        for text, command, style in btn_config:
            ttk.Button(
                toolbar,
                text=text,
                command=command,
                style=style
            ).pack(side=tk.LEFT, padx=3)
        
        # Botones de operaciones
        ttk.Button(
            toolbar,
            text="🔁 Limpiar NaN",
            command=self.dropna_prompt,
            style='Secondary.TButton'
        ).pack(side=tk.RIGHT, padx=3)
        
        ttk.Button(
            toolbar,
            text="🔄 Actualizar",
            command=self.refresh_data,
            style='Accent.TButton'
        ).pack(side=tk.RIGHT, padx=3)
        
        # NUEVO: Botón grande de calcular regresión AQUÍ TAMBIÉN
        calc_frame = tk.Frame(data_tab, bg='#FFD700', relief='raised', borderwidth=3)
        calc_frame.pack(fill=tk.X, padx=self.scale(10), pady=self.scale(5))
        
        calc_btn = tk.Button(
            calc_frame,
            text="⚙️ CALCULAR REGRESIÓN ",
            command=self.calculate_regression,
            font=('Segoe UI', self.scale(10), 'bold'),
            bg="#FC521E",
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
        
        # Frame principal con scroll
        main_frame = ttk.Frame(results_tab)
        main_frame.pack(expand=True, fill=tk.BOTH, padx=10, pady=10)
        
        # Estadísticas Descriptivas
        stats_frame = ttk.LabelFrame(
            main_frame,
            text="📈 Estadísticas Descriptivas",
            padding=10
        )
        stats_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Tabla de estadísticas
        stats_container = ttk.Frame(stats_frame)
        stats_container.pack(expand=True, fill=tk.BOTH)
        
        self.stats_table = ttk.Treeview(
            stats_container,
            columns=('Variable', 'N', 'Media', 'Mediana', 'Desv.Est', 'IQR', 'Min', 'Max'),
            show='headings',
            height=8
        )
        
        # Configurar columnas
        for col in self.stats_table['columns']:
            self.stats_table.heading(col, text=col)
            self.stats_table.column(col, width=self.scale(100), anchor='center')
        
        # Scrollbar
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
            text="🔢 Resultados de Regresión",
            padding=10
        )
        reg_frame.pack(expand=True, fill=tk.BOTH)
        
        # Text widget con scroll
        text_container = ttk.Frame(reg_frame)
        text_container.pack(expand=True, fill=tk.BOTH)
        
        theme = self.themes[self.current_theme]
        self.results_text = tk.Text(
            text_container,
            wrap=tk.WORD,
            font=('Consolas', self.scale(10)),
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
        
        # Toolbar para opciones de gráficos
        toolbar = ttk.Frame(graphs_tab)
        toolbar.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Label(
            toolbar,
            text="📊 Gráficos de Regresión",
            font=('Segoe UI', self.scale(12), 'bold')
        ).pack(side=tk.LEFT, padx=10)
        
        ttk.Button(
            toolbar,
            text="🔄 Actualizar Gráficos",
            command=self.update_graphs,
            style='Primary.TButton'
        ).pack(side=tk.RIGHT, padx=5)
        
        # Área para el canvas (se crea dinámicamente)
        self.graphs_container = ttk.Frame(graphs_tab)
        self.graphs_container.pack(expand=True, fill=tk.BOTH, padx=10, pady=10)

    # ==================== PESTAÑA DE DISTRIBUCIÓN ====================

    def create_distribution_tab(self):
        """Crea la pestaña de distribución"""
        dist_tab = ttk.Frame(self.notebook)
        self.notebook.add(dist_tab, text="📉 Distribución")
        
        main_frame = ttk.Frame(dist_tab)
        main_frame.pack(expand=True, fill=tk.BOTH, padx=15, pady=15)
        
        # Controles
        control_frame = ttk.LabelFrame(main_frame, text="Configuración", padding=10)
        control_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Selector de variable
        var_frame = ttk.Frame(control_frame)
        var_frame.pack(side=tk.LEFT, padx=10)
        
        ttk.Label(var_frame, text="Variable:").pack(side=tk.LEFT, padx=5)
        self.var_selector = ttk.Combobox(var_frame, state='readonly', width=15)
        self.var_selector.pack(side=tk.LEFT, padx=5)
        self.var_selector.bind('<<ComboboxSelected>>', self.update_distribution_plots)
        
        # Slider de bins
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
        
        # Gráfico
        graph_frame = ttk.LabelFrame(main_frame, text="Histograma y Polígono de Frecuencia", padding=10)
        graph_frame.pack(expand=True, fill=tk.BOTH, pady=(0, 10))
        
        self.dist_fig = Figure(figsize=(8, 5))
        self.dist_ax = self.dist_fig.add_subplot(111)
        self.dist_canvas = FigureCanvasTkAgg(self.dist_fig, graph_frame)
        self.dist_canvas.get_tk_widget().pack(expand=True, fill=tk.BOTH)
        
        # Tabla de frecuencias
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
        if data.empty:
            return
        
        # Limpiar ejes
        self.dist_ax.clear()
        
        # Crear histograma
        counts, bins, patches = self.dist_ax.hist(
            data,
            bins=self.bins,
            alpha=0.6,
            edgecolor='black',
            color='steelblue',
            label='Histograma'
        )
        
        # Polígono de frecuencia
        bin_centers = 0.5 * (bins[:-1] + bins[1:])
        self.dist_ax.plot(
            bin_centers,
            counts,
            marker='o',
            linestyle='-',
            linewidth=2,
            markersize=8,
            color='red',
            label='Polígono de Frecuencia'
        )
        
        # Configurar gráfico
        self.dist_ax.set_xlabel(selected_var, fontsize=11)
        self.dist_ax.set_ylabel('Frecuencia', fontsize=11)
        self.dist_ax.set_title(
            f'Distribución de {selected_var}',
            fontsize=13,
            fontweight='bold'
        )
        self.dist_ax.legend()
        self.dist_ax.grid(True, alpha=0.3)
        
        self.dist_fig.tight_layout()
        self.dist_canvas.draw()
        
        # Actualizar tabla
        self.update_frequency_table(data, bins, counts)

    def update_frequency_table(self, data, bins, counts):
        """Actualiza la tabla de frecuencias"""
        # Limpiar tabla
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
        
        # Toolbar
        toolbar = ttk.Frame(diag_tab)
        toolbar.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Label(
            toolbar,
            text="🔬 Diagnósticos del Modelo",
            font=('Segoe UI', self.scale(12), 'bold')
        ).pack(side=tk.LEFT, padx=10)
        
        ttk.Button(
            toolbar,
            text="🔄 Actualizar Diagnósticos",
            command=self.update_diagnostics,
            style='Primary.TButton'
        ).pack(side=tk.RIGHT, padx=5)
        
        # Área para gráficos de diagnóstico
        self.diagnostics_container = ttk.Frame(diag_tab)
        self.diagnostics_container.pack(expand=True, fill=tk.BOTH, padx=10, pady=10)

    # ==================== BARRA INFERIOR (TOOLBAR CRÍTICO) ====================

    def create_bottom_toolbar(self):
        """Crea la barra de herramientas inferior con botones GRANDES y VISIBLES"""
        theme = self.themes[self.current_theme]
        
        # NUEVO: Destruir toolbar anterior si existe
        if self.toolbar_frame:
            self.toolbar_frame.destroy()
        
        # Frame principal del toolbar con color MUY destacado
        self.toolbar_frame = tk.Frame(
            self.root,
            bg='#FF4444',  # ROJO BRILLANTE para que sea IMPOSIBLE no verlo
            relief='raised',
            borderwidth=5,
            height=80
        )
        self.toolbar_frame.pack(fill=tk.X, side=tk.BOTTOM, padx=0, pady=0)
        self.toolbar_frame.pack_propagate(False)  # Mantener altura fija
        
        # Frame interno con padding
        inner_frame = tk.Frame(self.toolbar_frame, bg='#FF4444')
        inner_frame.pack(expand=True, fill=tk.BOTH, padx=20, pady=10)
        
        # Label informativo a la izquierda MUY GRANDE
        info_label = tk.Label(
            inner_frame,
            text="⚠️ ACCIONES PRINCIPALES ⚠️",
            font=('Segoe UI', self.scale(14), 'bold'),
            bg='#FF4444',
            fg='white'
        )
        info_label.pack(side=tk.LEFT, padx=20)
        
        # Contenedor para botones
        btn_container = tk.Frame(inner_frame, bg='#FF4444')
        btn_container.pack(side=tk.RIGHT, fill=tk.Y)
        
        # BOTÓN DE REGRESIÓN - EL MÁS GRANDE Y VISIBLE
        regression_btn = tk.Button(
            btn_container,
            text="⚙️ CALCULAR\nREGRESIÓN",
            command=self.calculate_regression,
            font=('Segoe UI', self.scale(14), 'bold'),
            bg='#FFD700',  # DORADO
            fg='#000000',  # Negro
            activebackground='#FFA500',
            relief='raised',
            borderwidth=4,
            cursor='hand2',
            width=18,
            height=3
        )
        regression_btn.pack(side=tk.LEFT, padx=10)
        
        # Efecto hover para el botón de regresión
        def on_enter(e):
            regression_btn['bg'] = '#FFA500'
            
        def on_leave(e):
            regression_btn['bg'] = '#FFD700'
            
        regression_btn.bind('<Enter>', on_enter)
        regression_btn.bind('<Leave>', on_leave)
        
        # Otros botones más pequeños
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
            
            # Cambiar a la pestaña de resultados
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
        """Calcula estadísticas descriptivas sin mostrar mensajes ni cambiar pestaña"""
        self.update_dataframe()
        
        if self.df.empty:
            return
        
        # Limpiar tabla
        for item in self.stats_table.get_children():
            self.stats_table.delete(item)
        
        # Calcular estadísticas para cada columna numérica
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
                q75, q25 = np.percentile(data, [75, 25])
                iqr = q75 - q25
                min_val = np.min(data)
                max_val = np.max(data)
                
                stats_data.append((
                    col,
                    n,
                    f"{mean:.4f}",
                    f"{median:.4f}",
                    f"{std:.4f}",
                    f"{iqr:.4f}",
                    f"{min_val:.4f}",
                    f"{max_val:.4f}"
                ))
        
        # Insertar en tabla
        for row in stats_data:
            self.stats_table.insert('', 'end', values=row)
        
        # Actualizar selector de variables para distribución
        if hasattr(self, 'var_selector'):
            numeric_cols = [col for col in self.df.columns 
                          if pd.api.types.is_numeric_dtype(self.df[col])]
            self.var_selector['values'] = numeric_cols
            if numeric_cols:
                self.var_selector.current(0)
                self.update_distribution_plots()

    def calculate_regression(self):
        """Calcula el modelo de regresión"""
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=ValueWarning)
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                
                # Actualizar datos desde la tabla
                self.update_dataframe()
                
                # Verificar que hay datos
                if self.df.empty:
                    raise ValueError("No hay datos en la tabla. Por favor ingrese datos.")
                
                # Validar datos
                self.validate_data()
                
                # Eliminar filas con valores faltantes en columnas relevantes
                cols_needed = self.x_cols + [self.y_col]
                df_clean = self.df[cols_needed].dropna()
                
                if len(df_clean) < 2:
                    raise ValueError(
                        f"Se necesitan al menos 2 observaciones completas.\n"
                        f"Actualmente hay {len(df_clean)} observaciones válidas."
                    )
                
                # Verificar suficientes observaciones para el modelo
                n_obs = len(df_clean)
                n_params = len(self.x_cols) + 1  # +1 para el intercepto
                
                if n_obs <= n_params:
                    raise ValueError(
                        f"Necesita al menos {n_params + 1} observaciones válidas "
                        f"para {len(self.x_cols)} variable(s) independiente(s).\n"
                        f"Actualmente tiene {n_obs} observaciones."
                    )
                
                # Preparar datos para el modelo
                X = df_clean[self.x_cols]
                y = df_clean[self.y_col]
                
                # Agregar constante (intercepto)
                X = sm.add_constant(X)
                
                # Ajustar modelo OLS
                with np.errstate(divide='ignore', invalid='ignore'):
                    self.model = sm.OLS(y, X).fit()
                
                if self.model is None:
                    raise ValueError("No se pudo ajustar el modelo de regresión")
                
                # Verificar que el modelo se ajustó correctamente
                if not hasattr(self.model, 'params'):
                    raise ValueError("El modelo no generó parámetros válidos")
                
                # Mostrar resultados en la pestaña de resultados
                self.show_results()
                
                # Cambiar a la pestaña de resultados primero
                if hasattr(self, 'notebook'):
                    self.notebook.select(1)  # Pestaña de resultados
                
                # Actualizar gráficos (irá a pestaña de gráficos automáticamente)
                self.update_graphs()
                
                # Actualizar diagnósticos
                self.update_diagnostics()
                
                # Calcular estadísticas descriptivas si no se han calculado
                if not self.stats_table.get_children():
                    # Calcular pero sin cambiar de pestaña
                    self.calculate_descriptive_stats_silent()
                
                # Mensaje de éxito
                messagebox.showinfo(
                    "✅ Análisis Completado",
                    f"Modelo de regresión calculado exitosamente!\n\n"
                    f"📊 Observaciones: {int(self.model.nobs)}\n"
                    f"📈 R² = {self.model.rsquared:.4f}\n"
                    f"📉 R² Ajustado = {self.model.rsquared_adj:.4f}\n\n"
                    f"📋 Navegue por las pestañas para ver:\n"
                    f"  • Resultados: Coeficientes y estadísticas\n"
                    f"  • Gráficos: Visualizaciones del modelo\n"
                    f"  • Distribución: Histogramas de variables\n"
                    f"  • Diagnósticos: Validación del modelo"
                )
                
        except ValueError as ve:
            self.model = None
            messagebox.showerror("Error de Validación", str(ve))
        except Exception as e:
            self.model = None
            import traceback
            error_msg = f"Error al calcular regresión:\n{str(e)}\n\n"
            error_msg += "Detalles técnicos:\n" + traceback.format_exc()
            messagebox.showerror("Error en Regresión", error_msg)
            print("Error completo:")
            traceback.print_exc()

    def update_dataframe(self):
        """Actualiza el DataFrame desde la tabla"""
        try:
            if hasattr(self.table, 'model') and hasattr(self.table.model, 'df'):
                self.df = self.table.model.df.copy()
            
            # Convertir a numérico
            for col in self.df.columns:
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce')
            
            # Eliminar filas completamente vacías
            self.df = self.df.dropna(how='all').reset_index(drop=True)
            
        except Exception as e:
            messagebox.showerror("Error", f"Error al actualizar datos:\n{str(e)}")
            self.df = pd.DataFrame()

    def validate_data(self):
        """Valida los datos antes del análisis"""
        if self.df.empty:
            raise ValueError("El conjunto de datos está vacío")
        
        # Verificar columnas requeridas
        required_cols = self.x_cols + [self.y_col]
        missing_cols = [col for col in required_cols if col not in self.df.columns]
        
        if missing_cols:
            raise ValueError(f"Faltan columnas: {', '.join(missing_cols)}")
        
        # Verificar datos válidos
        valid_data = self.df[required_cols].dropna()
        
        if len(valid_data) < 2:
            raise ValueError("Se requieren al menos 2 observaciones válidas")
        
        # Verificar varianza
        for col in self.x_cols:
            if valid_data[col].var() == 0:
                raise ValueError(f"La variable {col} tiene varianza cero")
        
        if valid_data[self.y_col].var() == 0:
            raise ValueError(f"La variable dependiente {self.y_col} tiene varianza cero")
        
        # Verificar multicolinealidad perfecta
        if len(self.x_cols) > 1:
            corr_matrix = valid_data[self.x_cols].corr().abs()
            upper_tri = corr_matrix.where(
                np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
            )
            
            if (upper_tri > 0.999).any().any():
                raise ValueError("Existe multicolinealidad perfecta entre variables")

    def show_results(self):
        """Muestra los resultados del modelo"""
        if self.results_text is None or self.model is None:
            return
        
        self.results_text.delete(1.0, tk.END)
        
        # Preparar reporte
        report = []
        report.append("=" * 70)
        report.append("RESULTADOS DE REGRESIÓN")
        report.append("=" * 70)
        report.append("")
        
        # Información del modelo
        report.append("INFORMACIÓN DEL MODELO:")
        report.append(f"  Tipo: Regresión {'Simple' if len(self.x_cols) == 1 else 'Múltiple'}")
        report.append(f"  Observaciones: {int(self.model.nobs)}")
        report.append(f"  Variables independientes: {len(self.x_cols)}")
        report.append("")
        
        # Bondad de ajuste
        report.append("BONDAD DE AJUSTE:")
        report.append(f"  R²:                 {self.model.rsquared:.6f}")
        report.append(f"  R² Ajustado:        {self.model.rsquared_adj:.6f}")
        
        # Métricas adicionales
        try:
            y_true = self.model.model.endog
            y_pred = self.model.predict()
            
            mae = mean_absolute_error(y_true, y_pred)
            mse = mean_squared_error(y_true, y_pred)
            rmse = np.sqrt(mse)
            
            report.append(f"  MAE:                {mae:.6f}")
            report.append(f"  MSE:                {mse:.6f}")
            report.append(f"  RMSE:               {rmse:.6f}")
        except:
            pass
        
        # Criterios de información
        try:
            report.append(f"  AIC:                {self.model.aic:.4f}")
            report.append(f"  BIC:                {self.model.bic:.4f}")
        except:
            pass
        
        report.append("")
        
        # Coeficientes
        report.append("COEFICIENTES:")
        report.append(f"{'Variable':<15} {'Coef.':<15} {'Std Err':<15} {'t':<10} {'P>|t|':<10}")
        report.append("-" * 70)
        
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
                f"{display_name:<15} {coef:>14.6f} {stderr:>14.6f} "
                f"{t_val:>9.4f} {p_val:>9.6f} {sig}"
            )
        
        report.append("")
        report.append("Significancia: *** p<0.001, ** p<0.01, * p<0.05")
        report.append("")
        
        # Ecuación
        report.append("ECUACIÓN DE REGRESIÓN:")
        eq = self.build_equation_string()
        report.append(f"  {eq}")
        report.append("")
        
        # VIF para regresión múltiple
        if self.current_mode == 'multi' and len(self.x_cols) > 1:
            report.append("FACTOR DE INFLACIÓN DE VARIANZA (VIF):")
            try:
                X_for_vif = self.df[self.x_cols].dropna()
                for i, col in enumerate(self.x_cols):
                    vif = variance_inflation_factor(X_for_vif.values, i)
                    interpretation = "Bajo" if vif < 5 else "Moderado" if vif < 10 else "Alto"
                    report.append(f"  {col:<15} {vif:>10.4f}  ({interpretation})")
                report.append("")
                report.append("  Interpretación: VIF < 5 (Bajo), 5-10 (Moderado), >10 (Alto)")
            except Exception as e:
                report.append(f"  No se pudo calcular: {str(e)}")
            report.append("")
        
        # Estadístico F
        try:
            report.append("PRUEBA F:")
            report.append(f"  F-statistic:        {self.model.fvalue:.4f}")
            report.append(f"  Prob (F-statistic): {self.model.f_pvalue:.6f}")
            report.append("")
        except:
            pass
        
        report.append("=" * 70)
        
        # Insertar en widget
        self.results_text.insert(tk.END, "\n".join(report))

    def build_equation_string(self):
        """Construye la ecuación de regresión"""
        if self.model is None:
            return ""
        
        params = self.model.params
        terms = []
        
        # Intercepto
        const = params.get('const', 0.0)
        terms.append(f"{const:.4f}")
        
        # Variables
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
        """Actualiza los gráficos de regresión"""
        if self.model is None:
            # Mostrar mensaje si no hay modelo
            for widget in self.graphs_container.winfo_children():
                widget.destroy()
            
            msg_label = ttk.Label(
                self.graphs_container,
                text="⚠️ No hay modelo calculado\n\nCalcule la regresión primero usando el botón dorado",
                font=('Segoe UI', self.scale(14)),
                justify=tk.CENTER
            )
            msg_label.pack(expand=True)
            return
        
        # Limpiar contenedor
        for widget in self.graphs_container.winfo_children():
            widget.destroy()
        
        theme = self.themes[self.current_theme]
        
        try:
            if self.current_mode == 'simple':
                fig = self.create_simple_regression_plots(theme)
            else:
                fig = self.create_multiple_regression_plots(theme)
            
            # Mostrar gráfico
            canvas = FigureCanvasTkAgg(fig, self.graphs_container)
            canvas.draw()
            canvas.get_tk_widget().pack(expand=True, fill=tk.BOTH)
            
            # Cambiar a pestaña de gráficos
            self.notebook.select(2)
            
        except Exception as e:
            messagebox.showerror("Error", f"Error al generar gráficos:\n{str(e)}")
            import traceback
            traceback.print_exc()

    def create_simple_regression_plots(self, theme):
        """Crea gráficos mejorados para regresión simple"""
        # Crear figura con mejor resolución
        fig = Figure(figsize=(14, 10), dpi=100)
        fig.patch.set_facecolor(theme['plot_bg'])
        
        gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3, 
                     left=0.08, right=0.95, top=0.93, bottom=0.08)
        
        # 1. Gráfico principal de dispersión con línea de regresión
        ax1 = fig.add_subplot(gs[0, :])
        self.plot_scatter_with_line(ax1, theme)
        
        # 2. Residuos vs Ajustados
        ax2 = fig.add_subplot(gs[1, 0])
        self.plot_residuals_vs_fitted(ax2, theme)
        
        # 3. Q-Q Plot
        ax3 = fig.add_subplot(gs[1, 1])
        self.plot_qq(ax3, theme)
        
        # Título general
        fig.suptitle(
            f'Análisis de Regresión Lineal Simple - R² = {self.model.rsquared:.4f}',
            fontsize=16,
            fontweight='bold',
            y=0.98
        )
        
        return fig

    def plot_scatter_with_line(self, ax, theme):
        """Gráfico de dispersión mejorado con línea de regresión"""
        x_col = self.x_cols[0]
        x_data = self.df[x_col].dropna()
        y_data = self.df[self.y_col].dropna()
        
        # Alinear índices
        common_idx = x_data.index.intersection(y_data.index)
        x_data = x_data.loc[common_idx]
        y_data = y_data.loc[common_idx]
        
        # Scatter plot con mejor estilo
        scatter = ax.scatter(
            x_data, y_data, 
            alpha=0.7, 
            s=80, 
            c='#2E86DE',
            edgecolors='white',
            linewidths=1.5,
            label='Datos observados',
            zorder=3
        )
        
        # Línea de regresión
        x_range = np.linspace(x_data.min(), x_data.max(), 200)
        X_pred = sm.add_constant(pd.DataFrame({x_col: x_range}))
        y_pred = self.model.predict(X_pred)
        
        ax.plot(
            x_range, y_pred, 
            'r-', 
            linewidth=3, 
            label='Línea de regresión',
            zorder=2
        )
        
        # Intervalo de confianza (95%)
        predictions = self.model.get_prediction(X_pred)
        pred_summary = predictions.summary_frame(alpha=0.05)
        
        ax.fill_between(
            x_range,
            pred_summary['obs_ci_lower'],
            pred_summary['obs_ci_upper'],
            alpha=0.2,
            color='red',
            label='IC 95% predicción',
            zorder=1
        )
        
        # Intervalo de confianza de la media
        ax.fill_between(
            x_range,
            pred_summary['mean_ci_lower'],
            pred_summary['mean_ci_upper'],
            alpha=0.3,
            color='orange',
            label='IC 95% media',
            zorder=1
        )
        
        # Configuración mejorada
        ax.set_xlabel(x_col, fontsize=12, fontweight='bold')
        ax.set_ylabel(self.y_col, fontsize=12, fontweight='bold')
        ax.set_title(
            'Gráfico de Dispersión y Línea de Regresión',
            fontsize=14,
            fontweight='bold',
            pad=15
        )
        ax.legend(loc='best', framealpha=0.9, fontsize=10)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        
        # Ecuación en un cuadro más elegante
        eq = self.build_equation_string()
        r2 = self.model.rsquared
        r2_adj = self.model.rsquared_adj
        
        textstr = f'{eq}\n\nR² = {r2:.4f}\nR² Ajustado = {r2_adj:.4f}\nn = {int(self.model.nobs)}'
        
        props = dict(boxstyle='round,pad=0.8', facecolor='wheat', alpha=0.8, edgecolor='black', linewidth=2)
        ax.text(
            0.05, 0.95, textstr,
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment='top',
            bbox=props,
            family='monospace'
        )
        
        # Mejorar spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_linewidth(1.5)
        ax.spines['bottom'].set_linewidth(1.5)

    def plot_residuals_vs_fitted(self, ax, theme):
        """Gráfico mejorado de residuos vs valores ajustados"""
        y_pred = self.model.fittedvalues
        residuals = self.model.resid
        
        # Scatter con color según magnitud
        scatter = ax.scatter(
            y_pred, residuals, 
            alpha=0.6, 
            s=60,
            c=np.abs(residuals),
            cmap='RdYlGn_r',
            edgecolors='black',
            linewidths=0.5
        )
        
        # Línea de referencia en cero
        ax.axhline(y=0, color='red', linestyle='--', linewidth=2, label='y=0', zorder=1)
        
        # Línea de tendencia suavizada (LOWESS)
        from statsmodels.nonparametric.smoothers_lowess import lowess
        smoothed = lowess(residuals, y_pred, frac=0.3)
        ax.plot(
            smoothed[:, 0], smoothed[:, 1], 
            'b-', 
            linewidth=2.5, 
            alpha=0.8,
            label='Tendencia LOWESS'
        )
        
        # Configuración
        ax.set_xlabel('Valores Ajustados', fontsize=11, fontweight='bold')
        ax.set_ylabel('Residuos', fontsize=11, fontweight='bold')
        ax.set_title('Residuos vs Valores Ajustados', fontsize=12, fontweight='bold', pad=10)
        ax.legend(loc='best', framealpha=0.9)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        
        # Colorbar
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('|Residuo|', rotation=270, labelpad=15)
        
        # Mejorar spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    def plot_qq(self, ax, theme):
        """Q-Q Plot mejorado de normalidad"""
        residuals = self.model.resid
        
        # Crear Q-Q plot
        sm.qqplot(residuals, line='s', ax=ax, markerfacecolor='#3498db', 
                 markeredgecolor='white', markersize=8, alpha=0.7)
        
        # Mejorar la línea de referencia
        ax.get_lines()[0].set_color('#e74c3c')
        ax.get_lines()[0].set_linewidth(2.5)
        ax.get_lines()[0].set_linestyle('--')
        
        # Configuración
        ax.set_title('Q-Q Plot (Test de Normalidad)', fontsize=12, fontweight='bold', pad=10)
        ax.set_xlabel('Cuantiles Teóricos', fontsize=11, fontweight='bold')
        ax.set_ylabel('Cuantiles de la Muestra', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        
        # Agregar test de normalidad
        from scipy import stats
        _, p_value = stats.shapiro(residuals)
        
        textstr = f'Shapiro-Wilk\np-value = {p_value:.4f}'
        if p_value > 0.05:
            textstr += '\n✓ Normal'
            color = 'lightgreen'
        else:
            textstr += '\n✗ No normal'
            color = 'lightcoral'
        
        props = dict(boxstyle='round', facecolor=color, alpha=0.7)
        ax.text(0.05, 0.95, textstr, transform=ax.transAxes,
                fontsize=9, verticalalignment='top', bbox=props)
        
        # Mejorar spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    def create_multiple_regression_plots(self, theme):
        """Crea gráficos mejorados para regresión múltiple"""
        if len(self.x_cols) == 2:
            # Para 2 variables: incluir gráfico 3D mejorado
            fig = Figure(figsize=(16, 12), dpi=100)
            fig.patch.set_facecolor(theme['plot_bg'])
            
            gs = GridSpec(3, 2, figure=fig, hspace=0.35, wspace=0.3,
                         left=0.08, right=0.95, top=0.93, bottom=0.05)
            
            # 1. Gráfico 3D (más grande)
            ax1 = fig.add_subplot(gs[0:2, 0], projection='3d')
            self.plot_3d_regression(ax1, theme)
            
            # 2. Matriz de correlación
            ax2 = fig.add_subplot(gs[0, 1])
            self.plot_correlation_matrix(ax2, theme)
            
            # 3. Gráfico de residuos
            ax3 = fig.add_subplot(gs[1, 1])
            self.plot_residuals_vs_fitted(ax3, theme)
            
            # 4. Regresión parcial X1
            ax4 = fig.add_subplot(gs[2, 0])
            self.plot_partial_regression(ax4, theme, 0)
            
            # 5. Regresión parcial X2
            ax5 = fig.add_subplot(gs[2, 1])
            self.plot_partial_regression(ax5, theme, 1)
            
        else:
            # Para más de 2 variables
            fig = Figure(figsize=(16, 12), dpi=100)
            fig.patch.set_facecolor(theme['plot_bg'])
            
            n_plots = min(len(self.x_cols), 4)
            gs = GridSpec(3, 2, figure=fig, hspace=0.35, wspace=0.3,
                         left=0.08, right=0.95, top=0.93, bottom=0.05)
            
            # 1. Matriz de correlación (grande)
            ax1 = fig.add_subplot(gs[0, :])
            self.plot_correlation_matrix(ax1, theme)
            
            # 2-5. Regresiones parciales
            positions = [(1, 0), (1, 1), (2, 0), (2, 1)]
            for i in range(min(n_plots, 4)):
                ax = fig.add_subplot(gs[positions[i]])
                self.plot_partial_regression(ax, theme, i)
        
        # Título general
        fig.suptitle(
            f'Análisis de Regresión Múltiple - R² = {self.model.rsquared:.4f} - Variables: {len(self.x_cols)}',
            fontsize=16,
            fontweight='bold',
            y=0.98
        )
        
        return fig

    def plot_3d_regression(self, ax, theme):
        """Gráfico 3D mejorado para regresión con 2 variables"""
        x1_col = self.x_cols[0]
        x2_col = self.x_cols[1]
        
        # Datos válidos
        valid_data = self.df[[x1_col, x2_col, self.y_col]].dropna()
        
        x1 = valid_data[x1_col]
        x2 = valid_data[x2_col]
        y = valid_data[self.y_col]
        
        # Scatter 3D mejorado
        scatter = ax.scatter(
            x1, x2, y, 
            c=y, 
            cmap='viridis',
            marker='o', 
            s=80, 
            alpha=0.8,
            edgecolors='white',
            linewidths=1,
            label='Datos observados'
        )
        
        # Superficie de regresión suave
        x1_range = np.linspace(x1.min(), x1.max(), 30)
        x2_range = np.linspace(x2.min(), x2.max(), 30)
        x1_grid, x2_grid = np.meshgrid(x1_range, x2_range)
        
        X_pred = pd.DataFrame({
            x1_col: x1_grid.ravel(),
            x2_col: x2_grid.ravel()
        })
        X_pred = sm.add_constant(X_pred)
        
        y_pred = self.model.predict(X_pred).values.reshape(x1_grid.shape)
        
        # Superficie con transparencia y color
        surf = ax.plot_surface(
            x1_grid, x2_grid, y_pred,
            alpha=0.6,
            cmap='coolwarm',
            edgecolor='none',
            antialiased=True,
            shade=True
        )
        
        # Líneas de contorno en el plano inferior
        ax.contour(
            x1_grid, x2_grid, y_pred,
            zdir='z',
            offset=y.min() - (y.max() - y.min()) * 0.1,
            cmap='coolwarm',
            alpha=0.3,
            linewidths=1
        )
        
        # Configuración mejorada
        ax.set_xlabel(x1_col, fontsize=11, fontweight='bold', labelpad=10)
        ax.set_ylabel(x2_col, fontsize=11, fontweight='bold', labelpad=10)
        ax.set_zlabel(self.y_col, fontsize=11, fontweight='bold', labelpad=10)
        ax.set_title('Regresión Múltiple 3D', fontsize=13, fontweight='bold', pad=15)
        
        # Colorbar
        cbar = plt.colorbar(scatter, ax=ax, shrink=0.5, aspect=5)
        cbar.set_label(self.y_col, rotation=270, labelpad=15)
        
        # Vista desde ángulo óptimo
        ax.view_init(elev=20, azim=45)
        
        # Grid más sutil
        ax.grid(True, alpha=0.2, linestyle='--')
        
        # Fondo blanco
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False

    def plot_correlation_matrix(self, ax, theme):
        """Matriz de correlación mejorada"""
        corr_data = self.df[self.x_cols + [self.y_col]].corr()
        
        # Crear heatmap mejorado
        mask = np.triu(np.ones_like(corr_data, dtype=bool), k=1)
        
        sns.heatmap(
            corr_data,
            annot=True,
            fmt='.3f',
            cmap='RdBu_r',
            center=0,
            square=True,
            linewidths=2,
            cbar_kws={"shrink": 0.8, "label": "Correlación"},
            ax=ax,
            vmin=-1,
            vmax=1,
            annot_kws={'size': 10, 'weight': 'bold'}
        )
        
        ax.set_title('Matriz de Correlación de Pearson', fontsize=13, fontweight='bold', pad=15)
        
        # Rotar etiquetas
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0)

    def plot_partial_regression(self, ax, theme, var_index):
        """Gráfico mejorado de regresión parcial"""
        if var_index >= len(self.x_cols):
            ax.axis('off')
            return
        
        x_var = self.x_cols[var_index]
        other_vars = [v for v in self.x_cols if v != x_var]
        
        valid_data = self.df[[x_var] + other_vars + [self.y_col]].dropna()
        
        if len(valid_data) < 3:
            ax.text(0.5, 0.5, 'Datos insuficientes', ha='center', va='center', fontsize=12)
            ax.axis('off')
            return
        
        # Residuos de Y
        if other_vars:
            y_model = sm.OLS(
                valid_data[self.y_col],
                sm.add_constant(valid_data[other_vars])
            ).fit()
            y_resid = y_model.resid
            
            # Residuos de X
            x_model = sm.OLS(
                valid_data[x_var],
                sm.add_constant(valid_data[other_vars])
            ).fit()
            x_resid = x_model.resid
        else:
            y_resid = valid_data[self.y_col] - valid_data[self.y_col].mean()
            x_resid = valid_data[x_var] - valid_data[x_var].mean()
        
        # Scatter mejorado
        scatter = ax.scatter(
            x_resid, y_resid, 
            alpha=0.6, 
            s=60,
            c='#3498db',
            edgecolors='white',
            linewidths=1
        )
        
        # Línea de regresión parcial
        partial_model = sm.OLS(y_resid, sm.add_constant(x_resid)).fit()
        x_line = np.linspace(x_resid.min(), x_resid.max(), 100)
        y_line = partial_model.params[0] + partial_model.params[1] * x_line
        
        ax.plot(x_line, y_line, 'r-', linewidth=2.5, label='Regresión parcial')
        
        # Intervalo de confianza
        pred = partial_model.get_prediction(sm.add_constant(pd.DataFrame({0: x_line})))
        pred_summary = pred.summary_frame(alpha=0.05)
        
        ax.fill_between(
            x_line,
            pred_summary['mean_ci_lower'],
            pred_summary['mean_ci_upper'],
            alpha=0.2,
            color='red'
        )
        
        # Configuración
        ax.set_xlabel(f'Residuos de {x_var}', fontsize=10, fontweight='bold')
        ax.set_ylabel(f'Residuos de {self.y_col}', fontsize=10, fontweight='bold')
        ax.set_title(f'Regresión Parcial: {x_var}', fontsize=11, fontweight='bold', pad=10)
        ax.legend(loc='best', framealpha=0.9)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        
        # Coeficiente parcial
        coef = partial_model.params[1]
        p_val = partial_model.pvalues[1]
        
        textstr = f'β = {coef:.4f}\np = {p_val:.4f}'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.7)
        ax.text(0.05, 0.95, textstr, transform=ax.transAxes,
                fontsize=9, verticalalignment='top', bbox=props)
        
        # Mejorar spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    def update_diagnostics(self):
        """Actualiza los gráficos de diagnóstico mejorados"""
        if self.model is None:
            # Mostrar mensaje si no hay modelo
            for widget in self.diagnostics_container.winfo_children():
                widget.destroy()
            
            msg_label = ttk.Label(
                self.diagnostics_container,
                text="⚠️ No hay modelo calculado\n\nCalcule la regresión primero usando el botón dorado",
                font=('Segoe UI', self.scale(14)),
                justify=tk.CENTER
            )
            msg_label.pack(expand=True)
            return
        
        # Limpiar contenedor
        for widget in self.diagnostics_container.winfo_children():
            widget.destroy()
        
        theme = self.themes[self.current_theme]
        
        # Crear figura mejorada con 4 gráficos de diagnóstico
        fig = Figure(figsize=(14, 10), dpi=100)
        fig.patch.set_facecolor(theme['plot_bg'])
        
        gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3,
                     left=0.08, right=0.95, top=0.93, bottom=0.08)
        
        # 1. Residuos vs Ajustados
        ax1 = fig.add_subplot(gs[0, 0])
        self.plot_diagnostic_residuals_fitted(ax1, theme)
        
        # 2. Q-Q Plot
        ax2 = fig.add_subplot(gs[0, 1])
        self.plot_diagnostic_qq(ax2, theme)
        
        # 3. Scale-Location
        ax3 = fig.add_subplot(gs[1, 0])
        self.plot_scale_location(ax3, theme)
        
        # 4. Residuos vs Leverage
        ax4 = fig.add_subplot(gs[1, 1])
        self.plot_residuals_leverage(ax4, theme)
        
        # Título general
        fig.suptitle(
            'Diagnósticos del Modelo de Regresión',
            fontsize=16,
            fontweight='bold',
            y=0.98
        )
        
        # Mostrar
        canvas = FigureCanvasTkAgg(fig, self.diagnostics_container)
        canvas.draw()
        canvas.get_tk_widget().pack(expand=True, fill=tk.BOTH)
        
        # Cambiar a pestaña de diagnósticos
        self.notebook.select(4)

    def plot_diagnostic_residuals_fitted(self, ax, theme):
        """Gráfico de diagnóstico: Residuos vs Ajustados"""
        y_pred = self.model.fittedvalues
        residuals = self.model.resid
        
        # Estandarizar residuos
        std_resid = residuals / np.std(residuals)
        
        # Scatter con colores según magnitud
        scatter = ax.scatter(
            y_pred, std_resid,
            alpha=0.6,
            s=60,
            c=np.abs(std_resid),
            cmap='YlOrRd',
            edgecolors='black',
            linewidths=0.5
        )
        
        # Línea de referencia
        ax.axhline(y=0, color='red', linestyle='--', linewidth=2, label='y=0')
        
        # Líneas de alerta (±2 desv. estándar)
        ax.axhline(y=2, color='orange', linestyle=':', linewidth=1.5, alpha=0.7, label='±2σ')
        ax.axhline(y=-2, color='orange', linestyle=':', linewidth=1.5, alpha=0.7)
        
        # LOWESS smoothing
        from statsmodels.nonparametric.smoothers_lowess import lowess
        smoothed = lowess(std_resid, y_pred, frac=0.3)
        ax.plot(smoothed[:, 0], smoothed[:, 1], 'b-', linewidth=2.5, alpha=0.8, label='Tendencia')
        
        # Identificar outliers
        outliers = np.abs(std_resid) > 2
        if outliers.any():
            ax.scatter(y_pred[outliers], std_resid[outliers], 
                      s=100, facecolors='none', edgecolors='red', 
                      linewidths=2, label='Outliers')
        
        # Configuración
        ax.set_xlabel('Valores Ajustados', fontsize=11, fontweight='bold')
        ax.set_ylabel('Residuos Estandarizados', fontsize=11, fontweight='bold')
        ax.set_title('1. Residuos vs Ajustados (Linealidad)', fontsize=12, fontweight='bold', pad=10)
        ax.legend(loc='best', framealpha=0.9, fontsize=9)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        
        # Colorbar
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('|Residuo Std|', rotation=270, labelpad=15, fontsize=9)
        
        # Interpretación
        textstr = 'Buscar:\n• Patrón aleatorio\n• Sin tendencias\n• Varianza constante'
        props = dict(boxstyle='round', facecolor='lightblue', alpha=0.7)
        ax.text(0.02, 0.98, textstr, transform=ax.transAxes,
                fontsize=8, verticalalignment='top', bbox=props)
        
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    def plot_diagnostic_qq(self, ax, theme):
        """Q-Q Plot de diagnóstico mejorado"""
        residuals = self.model.resid
        
        # Crear Q-Q plot
        sm.qqplot(residuals, line='s', ax=ax, 
                 markerfacecolor='#3498db',
                 markeredgecolor='white',
                 markersize=8,
                 alpha=0.7)
        
        # Mejorar línea de referencia
        ax.get_lines()[0].set_color('#e74c3c')
        ax.get_lines()[0].set_linewidth(2.5)
        ax.get_lines()[0].set_linestyle('--')
        ax.get_lines()[0].set_label('Línea teórica')
        
        # Test de normalidad
        from scipy import stats
        _, p_value = stats.shapiro(residuals)
        
        # Interpretación
        if p_value > 0.05:
            result_text = f'✓ Normalidad\np = {p_value:.4f}\n(p > 0.05)'
            color = 'lightgreen'
        else:
            result_text = f'✗ No normalidad\np = {p_value:.4f}\n(p ≤ 0.05)'
            color = 'lightcoral'
        
        props = dict(boxstyle='round', facecolor=color, alpha=0.8, edgecolor='black', linewidth=1.5)
        ax.text(0.05, 0.95, result_text, transform=ax.transAxes,
                fontsize=9, verticalalignment='top', bbox=props, weight='bold')
        
        # Configuración
        ax.set_title('2. Q-Q Plot (Normalidad)', fontsize=12, fontweight='bold', pad=10)
        ax.set_xlabel('Cuantiles Teóricos', fontsize=11, fontweight='bold')
        ax.set_ylabel('Cuantiles Muestrales', fontsize=11, fontweight='bold')
        ax.legend(loc='lower right', framealpha=0.9, fontsize=9)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    def plot_scale_location(self, ax, theme):
        """Gráfico Scale-Location mejorado (Homocedasticidad)"""
        y_pred = self.model.fittedvalues
        residuals = self.model.resid
        
        # Residuos estandarizados
        std_resid = np.sqrt(np.abs(residuals / residuals.std()))
        
        # Scatter
        scatter = ax.scatter(
            y_pred, std_resid,
            alpha=0.6,
            s=60,
            c=std_resid,
            cmap='plasma',
            edgecolors='black',
            linewidths=0.5
        )
        
        # LOWESS smoothing
        from statsmodels.nonparametric.smoothers_lowess import lowess
        smoothed = lowess(std_resid, y_pred, frac=0.3)
        ax.plot(smoothed[:, 0], smoothed[:, 1], 'r-', linewidth=2.5, alpha=0.8, label='Tendencia')
        
        # Línea horizontal de referencia
        mean_std = np.mean(std_resid)
        ax.axhline(y=mean_std, color='blue', linestyle='--', linewidth=2, alpha=0.5, label=f'Media = {mean_std:.2f}')
        
        # Configuración
        ax.set_xlabel('Valores Ajustados', fontsize=11, fontweight='bold')
        ax.set_ylabel('√|Residuos Estandarizados|', fontsize=11, fontweight='bold')
        ax.set_title('3. Scale-Location (Homocedasticidad)', fontsize=12, fontweight='bold', pad=10)
        ax.legend(loc='best', framealpha=0.9, fontsize=9)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        
        # Colorbar
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('√|Residuo Std|', rotation=270, labelpad=15, fontsize=9)
        
        # Interpretación
        textstr = 'Buscar:\n• Línea horizontal\n• Dispersión uniforme\n• Sin embudo'
        props = dict(boxstyle='round', facecolor='lightyellow', alpha=0.7)
        ax.text(0.02, 0.98, textstr, transform=ax.transAxes,
                fontsize=8, verticalalignment='top', bbox=props)
        
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    def plot_residuals_leverage(self, ax, theme):
        """Gráfico Residuos vs Leverage mejorado (Puntos influyentes)"""
        try:
            influence = self.model.get_influence()
            leverage = influence.hat_matrix_diag
            std_resid = influence.resid_studentized_internal
            cooks_d = influence.cooks_distance[0]
            
            # Scatter con color según Cook's distance
            scatter = ax.scatter(
                leverage, std_resid,
                alpha=0.6,
                s=80,
                c=cooks_d,
                cmap='Reds',
                edgecolors='black',
                linewidths=0.5
            )
            
            # Línea de referencia
            ax.axhline(y=0, color='gray', linestyle='--', linewidth=1.5, alpha=0.7)
            
            # Líneas de Cook's distance
            x_range = np.linspace(leverage.min(), max(leverage.max(), 0.1), 100)
            for d in [0.5, 1.0]:
                y_pos = np.sqrt(d * len(leverage) * (1 - x_range) / x_range)
                y_neg = -y_pos
                ax.plot(x_range, y_pos, 'r--', linewidth=1.5, alpha=0.5)
                ax.plot(x_range, y_neg, 'r--', linewidth=1.5, alpha=0.5)
                if d == 0.5:
                    ax.text(x_range[-1]*0.8, y_pos[-1], "Cook's d=0.5", 
                           fontsize=8, color='red', alpha=0.7)
            
            # Identificar puntos influyentes
            influential = cooks_d > 4 / len(leverage)
            if influential.any():
                ax.scatter(leverage[influential], std_resid[influential],
                          s=150, facecolors='none', edgecolors='red',
                          linewidths=3, label='Puntos influyentes', zorder=5)
                
                # Etiquetar puntos influyentes
                for idx in np.where(influential)[0][:3]:  # Solo primeros 3
                    ax.annotate(f'{idx}',
                               (leverage[idx], std_resid[idx]),
                               xytext=(5, 5), textcoords='offset points',
                               fontsize=8, color='red', weight='bold')
            
            # Configuración
            ax.set_xlabel('Leverage', fontsize=11, fontweight='bold')
            ax.set_ylabel('Residuos Studentizados', fontsize=11, fontweight='bold')
            ax.set_title('4. Residuos vs Leverage (Influencia)', fontsize=12, fontweight='bold', pad=10)
            ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
            
            if influential.any():
                ax.legend(loc='best', framealpha=0.9, fontsize=9)
            
            # Colorbar
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label("Cook's Distance", rotation=270, labelpad=15, fontsize=9)
            
            # Interpretación
            n_influential = np.sum(influential)
            textstr = f'Puntos influyentes:\n{n_influential}\n\nBuscar:\n• Cook\'s d > 1\n• Alto leverage'
            color = 'lightcoral' if n_influential > 0 else 'lightgreen'
            props = dict(boxstyle='round', facecolor=color, alpha=0.7)
            ax.text(0.02, 0.98, textstr, transform=ax.transAxes,
                    fontsize=8, verticalalignment='top', bbox=props)
            
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            
        except Exception as e:
            ax.text(0.5, 0.5, f'No disponible\n{str(e)}', 
                   ha='center', va='center', fontsize=10)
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
        
        # Tamaño
        dialog.geometry(f"{self.scale(450)}x{self.scale(300)}")
        
        # Frame principal
        main_frame = ttk.Frame(dialog, padding=20)
        main_frame.pack(expand=True, fill=tk.BOTH)
        
        ttk.Label(
            main_frame,
            text="Ingrese los valores de las variables independientes:",
            font=('Segoe UI', self.scale(11), 'bold')
        ).pack(pady=(0, 15))
        
        # Frame para entradas
        entries_frame = ttk.Frame(main_frame)
        entries_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        
        entries = {}
        
        for i, x_col in enumerate(self.x_cols):
            row_frame = ttk.Frame(entries_frame)
            row_frame.pack(fill=tk.X, pady=5)
            
            ttk.Label(
                row_frame,
                text=f"{x_col}:",
                width=10
            ).pack(side=tk.LEFT, padx=5)
            
            var = tk.StringVar(value="")
            entry = ttk.Entry(row_frame, textvariable=var, font=('Segoe UI', self.scale(10)))
            entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
            entries[x_col] = var
            
            # Focus en primer campo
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
        
        # Función de predicción
        def do_predict():
            try:
                x_vals = []
                for x_col in self.x_cols:
                    val_str = entries[x_col].get().strip()
                    if not val_str:
                        raise ValueError(f"Falta valor para {x_col}")
                    x_vals.append(float(val_str))
                
                # Preparar datos para predicción
                X_pred = pd.DataFrame([x_vals], columns=self.x_cols)
                X_pred = sm.add_constant(X_pred)
                
                # Predecir
                y_pred = float(self.model.predict(X_pred)[0])
                
                # Intervalo de confianza
                pred_obj = self.model.get_prediction(X_pred)
                pred_summary = pred_obj.summary_frame(alpha=0.05)
                
                lower = pred_summary['obs_ci_lower'].iloc[0]
                upper = pred_summary['obs_ci_upper'].iloc[0]
                
                # Mostrar resultado
                result_text = (
                    f"{self.y_col} = {y_pred:.4f}\n"
                    f"IC 95%: [{lower:.4f}, {upper:.4f}]"
                )
                result_var.set(result_text)
                
                # Guardar en historial
                record = {col: val for col, val in zip(self.x_cols, x_vals)}
                record['Y_pred'] = y_pred
                record['CI_lower'] = lower
                record['CI_upper'] = upper
                self.prediction_history.append(record)
                
            except ValueError as e:
                messagebox.showerror("Error de Entrada", str(e))
            except Exception as e:
                messagebox.showerror("Error", f"Error en predicción:\n{str(e)}")
        
        # Botones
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

    def add_column(self):
        """Agrega una columna al DataFrame"""
        new_col = f'X{len(self.x_cols) + 1}'
        self.x_cols.append(new_col)
        self.df[new_col] = np.nan
        self.refresh_data()

    def remove_column(self):
        """Elimina la última columna X"""
        if len(self.x_cols) > 1:
            removed = self.x_cols.pop()
            if removed in self.df.columns:
                self.df = self.df.drop(columns=removed)
            self.refresh_data()

    def refresh_data(self):
        """Refresca la visualización de datos"""
        try:
            if self.table and hasattr(self.table, 'model'):
                self.table.model.df = self.df.copy()
                self.table.redraw()
            
            # Actualizar selector de variables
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
            # Intentar con diferentes codificaciones
            new_df = None
            for encoding in ['utf-8', 'latin1', 'cp1252', 'iso-8859-1']:
                try:
                    new_df = pd.read_csv(file_path, encoding=encoding)
                    break
                except:
                    continue
            
            if new_df is None:
                raise ValueError("No se pudo leer el archivo con las codificaciones disponibles")
            
            if new_df.empty or len(new_df.columns) == 0:
                raise ValueError("El archivo CSV está vacío")
            
            # Configurar según modo actual
            if self.current_mode is None:
                self.setup_from_imported_data(new_df)
            else:
                self.adapt_imported_data(new_df)
                
        except Exception as e:
            messagebox.showerror("Error de Importación", f"Error:\n{str(e)}")

    def setup_from_imported_data(self, new_df):
        """Configura el análisis desde datos importados"""
        if len(new_df.columns) < 2:
            messagebox.showerror("Error", "El archivo debe tener al menos 2 columnas")
            return
        
        dialog = tk.Toplevel(self.root)
        dialog.title("Configurar Variables")
        dialog.transient(self.root)
        dialog.grab_set()
        
        dialog.geometry(f"{self.scale(500)}x{self.scale(400)}")
        
        main_frame = ttk.Frame(dialog, padding=20)
        main_frame.pack(expand=True, fill=tk.BOTH)
        
        ttk.Label(
            main_frame,
            text=f"Archivo: {len(new_df)} filas, {len(new_df.columns)} columnas",
            font=('Segoe UI', self.scale(11), 'bold')
        ).pack(pady=(0, 15))
        
        # Variable dependiente
        y_frame = ttk.LabelFrame(main_frame, text="Variable Dependiente (Y)", padding=10)
        y_frame.pack(fill=tk.X, pady=5)
        
        y_var = tk.StringVar(value=new_df.columns[-1])
        y_combo = ttk.Combobox(
            y_frame,
            textvariable=y_var,
            values=list(new_df.columns),
            state='readonly',
            width=30
        )
        y_combo.pack()
        
        # Variables independientes
        x_frame = ttk.LabelFrame(main_frame, text="Variables Independientes (X)", padding=10)
        x_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        # Canvas con scroll
        canvas = tk.Canvas(x_frame, height=self.scale(150))
        scrollbar = ttk.Scrollbar(x_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Checkboxes para variables X
        x_vars = {}
        for col in new_df.columns:
            if col != y_var.get():
                var = tk.BooleanVar(value=True)
                cb = ttk.Checkbutton(scrollable_frame, text=col, variable=var)
                cb.pack(anchor='w', pady=2)
                x_vars[col] = var
        
        # Función para aplicar configuración
        def apply_config():
            selected_y = y_var.get()
            selected_x = [col for col, var in x_vars.items() 
                         if var.get() and col != selected_y]
            
            if not selected_x:
                messagebox.showwarning("Advertencia", "Seleccione al menos una variable X")
                return
            
            # Configurar variables internas
            self.y_col = 'Y'
            self.x_cols = [f'X{i+1}' for i in range(len(selected_x))]
            
            # Crear nuevo DataFrame
            new_data = {}
            for i, col in enumerate(selected_x):
                new_data[self.x_cols[i]] = pd.to_numeric(new_df[col], errors='coerce')
            new_data[self.y_col] = pd.to_numeric(new_df[selected_y], errors='coerce')
            
            self.df = pd.DataFrame(new_data)
            
            # Configurar modo
            self.current_mode = 'simple' if len(self.x_cols) == 1 else 'multi'
            
            dialog.destroy()
            self.setup_workspace(self.current_mode)
            self.refresh_data()
            
            messagebox.showinfo(
                "Importación Exitosa",
                f"Datos importados correctamente:\n"
                f"• {len(self.df)} observaciones\n"
                f"• Variables X: {', '.join(selected_x)}\n"
                f"• Variable Y: {selected_y}"
            )
        
        # Botones
        btn_frame = ttk.Frame(main_frame)
        btn_frame.pack(pady=10)
        
        ttk.Button(btn_frame, text="Cancelar", command=dialog.destroy).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Aplicar", command=apply_config, style='Primary.TButton').pack(side=tk.LEFT, padx=5)

    def adapt_imported_data(self, new_df):
        """Adapta datos importados al workspace actual"""
        required_cols = self.x_cols + [self.y_col]
        
        if len(new_df.columns) < len(required_cols):
            messagebox.showerror(
                "Error",
                f"El archivo debe tener al menos {len(required_cols)} columnas"
            )
            return
        
        dialog = tk.Toplevel(self.root)
        dialog.title("Mapear Columnas")
        dialog.transient(self.root)
        dialog.grab_set()
        
        dialog.geometry(f"{self.scale(450)}x{self.scale(350)}")
        
        main_frame = ttk.Frame(dialog, padding=20)
        main_frame.pack(expand=True, fill=tk.BOTH)
        
        ttk.Label(
            main_frame,
            text="Mapear columnas del CSV a variables del modelo:",
            font=('Segoe UI', self.scale(11), 'bold')
        ).pack(pady=(0, 15))
        
        # Crear mapeos
        mappings_frame = ttk.Frame(main_frame)
        mappings_frame.pack(fill=tk.BOTH, expand=True)
        
        mappings = {}
        
        for i, req_col in enumerate(required_cols):
            row_frame = ttk.Frame(mappings_frame)
            row_frame.pack(fill=tk.X, pady=5)
            
            ttk.Label(row_frame, text=f"{req_col}:", width=10).pack(side=tk.LEFT, padx=5)
            
            var = tk.StringVar(value=new_df.columns[min(i, len(new_df.columns)-1)])
            combo = ttk.Combobox(
                row_frame,
                textvariable=var,
                values=list(new_df.columns),
                state='readonly',
                width=25
            )
            combo.pack(side=tk.LEFT, padx=5)
            mappings[req_col] = var
        
        # Función para aplicar mapeo
        def apply_mapping():
            selected_cols = [mappings[c].get() for c in required_cols]
            
            if len(selected_cols) != len(set(selected_cols)):
                messagebox.showwarning(
                    "Advertencia",
                    "No puede mapear múltiples variables a la misma columna"
                )
                return
            
            # Crear nuevo DataFrame
            new_data = {}
            for req_col in required_cols:
                csv_col = mappings[req_col].get()
                new_data[req_col] = pd.to_numeric(new_df[csv_col], errors='coerce')
            
            self.df = pd.DataFrame(new_data)
            
            dialog.destroy()
            self.refresh_data()
            
            messagebox.showinfo(
                "Importación Exitosa",
                f"Datos importados: {len(self.df)} observaciones"
            )
        
        # Botones
        btn_frame = ttk.Frame(main_frame)
        btn_frame.pack(pady=15)
        
        ttk.Button(btn_frame, text="Cancelar", command=dialog.destroy).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Aplicar", command=apply_mapping, style='Primary.TButton').pack(side=tk.LEFT, padx=5)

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
                # Encabezado
                f.write("=" * 80 + "\n")
                f.write("ANÁLISIS DE REGRESIÓN - RESULTADOS COMPLETOS\n")
                f.write("=" * 80 + "\n\n")
                
                # Estadísticas descriptivas
                f.write("ESTADÍSTICAS DESCRIPTIVAS\n")
                f.write("-" * 80 + "\n")
                for item in self.stats_table.get_children():
                    values = self.stats_table.item(item)['values']
                    f.write(str(values) + "\n")
                f.write("\n")
                
                # Resultados de regresión
                f.write("RESULTADOS DE REGRESIÓN\n")
                f.write("-" * 80 + "\n")
                f.write(self.results_text.get(1.0, tk.END))
                f.write("\n")
                
                # Historial de predicciones
                if self.prediction_history:
                    f.write("PREDICCIONES REALIZADAS\n")
                    f.write("-" * 80 + "\n")
                    for i, pred in enumerate(self.prediction_history, 1):
                        f.write(f"\nPredicción {i}:\n")
                        for key, value in pred.items():
                            f.write(f"  {key}: {value:.4f}\n")
                
                f.write("\n" + "=" * 80 + "\n")
            
            messagebox.showinfo("Éxito", f"Resultados exportados correctamente a:\n{file_path}")
            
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
        self.x_cols = []
        self.y_col = 'Y'
        self.model = None
        self.prediction_history = []
        self.current_mode = None
        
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
        
        # Limpiar widgets del root (excepto menú)
        for widget in self.root.winfo_children():
            if not isinstance(widget, tk.Menu):
                try:
                    widget.destroy()
                except:
                    pass

    def show_quick_guide(self):
        """Muestra la guía rápida"""
        guide_text = """
GUÍA RÁPIDA - REGRESSION ANALYZER PRO

1. INICIO
   • Seleccione tipo de análisis (Simple o Múltiple)
   • Para múltiple: especifique número de variables

2. INGRESO DE DATOS
   • Manual: Use la tabla editable
   • CSV: Archivo > Importar CSV
   • Botones: ➕ Agregar, ➖ Eliminar, 🔁 Limpiar NaN

3. ANÁLISIS
   • 📉 CALCULAR ESTADÍSTICAS: Descriptivas básicas
   • ⚙️ CALCULAR REGRESIÓN: Ajusta el modelo (PRINCIPAL)
   • Revise resultados en pestañas

4. VISUALIZACIÓN
   • 📊 Resultados: Métricas y coeficientes
   • 📈 Gráficos: Visualizaciones del modelo
   • 📉 Distribución: Histogramas y frecuencias
   • 🔍 Diagnósticos: Validación del modelo

5. PREDICCIÓN
   • 🔮 PREDECIR VALORES: Ingrese X para obtener Y
   • Incluye intervalos de confianza

6. EXPORTACIÓN
   • 💾 Exportar CSV: Guarda datos
   • 📄 EXPORTAR TODO: Reporte completo

BARRA DE HERRAMIENTAS INFERIOR
   La barra azul en la parte inferior contiene los botones principales:
   - CALCULAR ESTADÍSTICAS (verde)
   - CALCULAR REGRESIÓN (rojo) ← El más importante
   - PREDECIR VALORES (azul)
   - EXPORTAR TODO (verde)

ATAJOS
   • Ctrl+V: Pegar datos en tabla
   • Tema: Menú > Tema
   
¡Comience con datos de ejemplo desde Ayuda > Cargar Ejemplo!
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
Regression Analyzer Pro
Versión 2.0 - Fixed Edition

Aplicación profesional para análisis de regresión lineal 
simple y múltiple.

Características:
• Regresión Simple y Múltiple
• Visualizaciones avanzadas (2D y 3D)
• Análisis estadístico completo
• Diagnósticos de modelo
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
        if self.current_mode is None:
            messagebox.showinfo(
                "Información",
                "Primero seleccione el tipo de análisis (Simple o Múltiple)"
            )
            return
        
        try:
            if self.current_mode == 'simple':
                # Ejemplo de regresión simple
                example_data = {
                    'X': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
                    'Y': [2.1, 3.9, 6.2, 8.1, 9.8, 12.3, 14.1, 16.2, 18.1, 20.0, 22.3, 24.5]
                }
            else:
                # Ejemplo de regresión múltiple
                if len(self.x_cols) == 2:
                    example_data = {
                        'X1': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
                        'X2': [5, 4, 6, 3, 7, 2, 8, 1, 9, 4, 5, 3],
                        'Y': [3.2, 4.8, 6.5, 7.8, 9.1, 10.5, 12.1, 13.8, 15.2, 16.9, 18.5, 20.2]
                    }
                else:
                    # Para más variables
                    example_data = {}
                    np.random.seed(42)
                    for i, x_col in enumerate(self.x_cols):
                        example_data[x_col] = np.random.randn(12) * 2 + 10
                    
                    # Y como combinación lineal
                    y = np.zeros(12)
                    for i, x_col in enumerate(self.x_cols):
                        y += example_data[x_col] * (i + 1)
                    y += np.random.randn(12) * 0.5 + 5
                    example_data['Y'] = y
            
            self.df = pd.DataFrame(example_data)
            self.refresh_data()
            
            messagebox.showinfo(
                "Ejemplo Cargado",
                f"Se cargaron {len(self.df)} observaciones de ejemplo.\n"
                f"Ahora puede calcular las estadísticas y la regresión.\n\n"
                f"Use el botón '⚙️ CALCULAR REGRESIÓN' en la barra inferior."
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