ax.spines[spine].set_color(theme['grid'])

    def plot_residuals_vs_fitted(self, ax, theme, fig):
        """Residuos vs valores ajustados mejorado"""
        try:
            y_pred = self.model.fittedvalues
            residuals = self.model.resid
            
            # Scatter con color según magnitud del residuo
            scatter = ax.scatter(
                y_pred, residuals,
                alpha=0.7,
                s=70,
                c=np.abs(residuals),
                cmap='RdYlGn_r',
                edgecolors='black',
                linewidths=0.8,
                zorder=3
            )
            
            # Línea de referencia en y=0
            ax.axhline(
                y=0,
                color='red',
                linestyle='--',
                linewidth=2.5,
                label='y = 0',
                zorder=2,
                alpha=0.8
            )
            
            # Líneas de ±2 desviaciones estándar
            std_resid = np.std(residuals)
            ax.axhline(
                y=2*std_resid,
                color='orange',
                linestyle=':',
                linewidth=2,
                alpha=0.6,
                label='±2σ'
            )
            ax.axhline(
                y=-2*std_resid,
                color='orange',
                linestyle=':',
                linewidth=2,
                alpha=0.6
            )
            
            # LOWESS smoothing para detectar patrones
            from statsmodels.nonparametric.smoothers_lowess import lowess
            smoothed = lowess(residuals, y_pred, frac=0.3)
            ax.plot(
                smoothed[:, 0], smoothed[:, 1],
                color='blue',
                linewidth=3,
                alpha=0.9,
                label='Tendencia (LOWESS)',
                zorder=4
            )
            
            # Configuración
            ax.set_xlabel('Valores Ajustados', fontsize=11, fontweight='bold', color=theme['fg'])
            ax.set_ylabel('Residuos', fontsize=11, fontweight='bold', color=theme['fg'])
            ax.set_title(
                'Residuos vs Valores Ajustados',
                fontsize=13,
                fontweight='bold',
                pad=15,
                color=theme['primary']
            )
            
            # Grid
            ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8, color=theme['grid'])
            ax.set_axisbelow(True)
            
            # Leyenda
            ax.legend(loc='best', fontsize=9, framealpha=0.9)
            
            # Colorbar con figura correcta
            fig.colorbar(scatter, ax=ax, label='|Residuo|', pad=0.02)
            
            # Identificar outliers
            outliers = np.abs(residuals) > 2 * std_resid
            n_outliers = np.sum(outliers)
            
            if n_outliers > 0:
                ax.scatter(
                    y_pred[outliers],
                    residuals[outliers],
                    s=120,
                    facecolors='none',
                    edgecolors='red',
                    linewidths=2.5,
                    label=f'Outliers ({n_outliers})',
                    zorder=5
                )
            
            # Información de homocedasticidad
            from scipy.stats import pearsonr
            corr, p_val = pearsonr(y_pred, np.abs(residuals))
            
            if p_val < 0.05:
                homo_text = f'⚠ Heterocedasticidad\n(p = {p_val:.4f})'
                box_color = '#FFB6C1'
            else:
                homo_text = f'✓ Homocedasticidad\n(p = {p_val:.4f})'
                box_color = '#90EE90'
            
            props = dict(
                boxstyle='round,pad=0.6',
                facecolor=box_color,
                alpha=0.9,
                edgecolor=theme['primary'],
                linewidth=2
            )
            
            ax.text(
                0.02, 0.98,
                homo_text,
                transform=ax.transAxes,
                fontsize=9,
                verticalalignment='top',
                bbox=props,
                fontweight='bold'
            )
            
            # Spines
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            for spine in ['left', 'bottom']:
                ax.spines[spine].set_linewidth(1.5)
                ax.spines[spine].set_color(theme['grid'])
                
        except Exception as e:
            ax.text(0.5, 0.5, f'Error:\n{str(e)}', ha='center', va='center', color='red')
            ax.axis('off')

    def plot_residuals_distribution(self, ax, theme):
        """Distribución de residuos con histograma y curva normal"""
        try:
            residuals = self.model.resid
            
            # Histograma
            n, bins, patches = ax.hist(
                residuals,
                bins=20,
                density=True,
                alpha=0.7,
                color='steelblue',
                edgecolor='black',
                linewidth=1.2,
                label='Histograma'
            )
            
            # Curva normal teórica
            mu = np.mean(residuals)
            sigma = np.std(residuals)
            x = np.linspace(residuals.min(), residuals.max(), 100)
            from scipy.stats import norm
            ax.plot(
                x,
                norm.pdf(x, mu, sigma),
                'r-',
                linewidth=3,
                label=f'Normal(μ={mu:.2f}, σ={sigma:.2f})',
                alpha=0.9
            )
            
            # KDE (Kernel Density Estimation)
            from scipy.stats import gaussian_kde
            kde = gaussian_kde(residuals)
            ax.plot(
                x,
                kde(x),
                'g--',
                linewidth=2.5,
                label='KDE',
                alpha=0.8
            )
            
            # Configuración
            ax.set_xlabel('Residuos', fontsize=11, fontweight='bold', color=theme['fg'])
            ax.set_ylabel('Densidad', fontsize=11, fontweight='bold', color=theme['fg'])
            ax.set_title(
                'Distribución de Residuos',
                fontsize=13,
                fontweight='bold',
                pad=15,
                color=theme['primary']
            )
            
            # Grid
            ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8, color=theme['grid'])
            ax.set_axisbelow(True)
            
            # Leyenda
            ax.legend(loc='best', fontsize=9, framealpha=0.9)
            
            # Test de normalidad
            from scipy.stats import shapiro
            stat, p_value = shapiro(residuals)
            
            if p_value > 0.05:
                norm_text = f'✓ Normalidad\nShapiro-Wilk\np = {p_value:.4f}'
                box_color = '#90EE90'
            else:
                norm_text = f'⚠ No normalidad\nShapiro-Wilk\np = {p_value:.4f}'
                box_color = '#FFB6C1'
            
            props = dict(
                boxstyle='round,pad=0.6',
                facecolor=box_color,
                alpha=0.9,
                edgecolor=theme['primary'],
                linewidth=2
            )
            
            ax.text(
                0.98, 0.98,
                norm_text,
                transform=ax.transAxes,
                fontsize=9,
                verticalalignment='top',
                horizontalalignment='right',
                bbox=props,
                fontweight='bold'
            )
            
            # Spines
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            for spine in ['left', 'bottom']:
                ax.spines[spine].set_linewidth(1.5)
                ax.spines[spine].set_color(theme['grid'])
                
        except Exception as e:
            ax.text(0.5, 0.5, f'Error:\n{str(e)}', ha='center', va='center', color='red')
            ax.axis('off')

    def plot_partial_regression(self, ax, theme, var_index, fig):
        """Gráfico de regresión parcial profesional"""
        try:
            if var_index >= len(self.x_cols):
                ax.axis('off')
                return
            
            x_var = self.x_cols[var_index]
            other_vars = [v for v in self.x_cols if v != x_var]
            
            valid_data = self.df[[x_var] + other_vars + [self.y_col]].dropna()
            
            if len(valid_data) < 3:
                ax.text(0.5, 0.5, 'Datos\ninsuficientes',
                       ha='center', va='center', fontsize=11, color='gray')
                ax.axis('off')
                return
            
            # Calcular residuos parciales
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
            
            # Scatter plot mejorado con gradiente de color
            scatter = ax.scatter(
                x_resid, y_resid,
                alpha=0.7,
                s=70,
                c=y_resid,
                cmap='viridis',
                edgecolors='white',
                linewidths=1.2,
                zorder=3
            )
            
            # Línea de regresión
            partial_model = sm.OLS(y_resid, sm.add_constant(x_resid)).fit()
            x_line = np.linspace(x_resid.min(), x_resid.max(), 100)
            y_line = partial_model.params[0] + partial_model.params[1] * x_line
            
            ax.plot(
                x_line, y_line,
                color='red',
                linewidth=3,
                label='Regresión Parcial',
                zorder=2,
                alpha=0.8
            )
            
            # Intervalo de confianza
            try:
                predict_mean_se = partial_model.get_prediction(
                    sm.add_constant(x_line)
                ).summary_frame(alpha=0.05)
                
                ax.fill_between(
                    x_line,
                    predict_mean_se['obs_ci_lower'],
                    predict_mean_se['obs_ci_upper'],
                    alpha=0.2,
                    color='red',
                    label='IC 95%',
                    zorder=1
                )
            except:
                pass
            
            # Estilo del gráfico
            ax.set_xlabel(
                f'{x_var} (Residuos)',
                fontsize=10,
                fontweight='bold',
                color=theme['fg']
            )
            ax.set_ylabel(
                f'{self.y_col} (Residuos)',
                fontsize=10,
                fontweight='bold',
                color=theme['fg']
            )
            
            # Obtener coeficiente del modelo completo
            full_coef = self.model.params.get(x_var, 0)
            partial_coef = partial_model.params[1]
            p_val = partial_model.pvalues[1]
            
            # Significancia
            sig_stars = ""
            if p_val < 0.001:
                sig_stars = "***"
            elif p_val < 0.01:
                sig_stars = "**"
            elif p_val < 0.05:
                sig_stars = "*"
            
            # Título con información clave
            title_text = f'{x_var}'
            ax.set_title(
                title_text,
                fontsize=11,
                fontweight='bold',
                pad=12,
                color=theme['primary']
            )
            
            # Cuadro de estadísticas mejorado
            stats_text = (
                f'β = {full_coef:.4f} {sig_stars}\n'
                f'p = {p_val:.4f}\n'
                f'R²ₚ = {partial_model.rsquared:.3f}'
            )
            
            # Color del cuadro según significancia
            if p_val < 0.05:
                box_color = '#90EE90'  # Verde claro
            elif p_val < 0.1:
                box_color = '#FFE4B5'  # Amarillo claro
            else:
                box_color = '#FFB6C1'  # Rosa claro
            
            props = dict(
                boxstyle='round,pad=0.6',
                facecolor=box_color,
                alpha=0.85,
                edgecolor=theme['primary'],
                linewidth=2
            )
            
            ax.text(
                0.97, 0.97,
                stats_text,
                transform=ax.transAxes,
                fontsize=9,
                verticalalignment='top',
                horizontalalignment='right',
                bbox=props,
                fontweight='bold',
                family='monospace'
            )
            
            # Leyenda mejorada
            ax.legend(
                loc='upper left',
                fontsize=8,
                framealpha=0.9,
                edgecolor=theme['grid']
            )
            
            # Grid sutil
            ax.grid(True, alpha=0.25, linestyle='--', linewidth=0.8, color=theme['grid'])
            ax.set_axisbelow(True)
            
            # Línea en y=0
            ax.axhline(y=0, color='gray', linestyle=':', linewidth=1.5, alpha=0.5, zorder=0)
            ax.axvline(x=0, color='gray', linestyle=':', linewidth=1.5, alpha=0.5, zorder=0)
            
            # Spines más sutiles
            for spine in ax.spines.values():
                spine.set_linewidth(1.5)
                spine.set_color(theme['grid'])
            
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            
            # Colorbar pequeño - usando la figura correcta
            try:
                from mpl_toolkits.axes_grid1.inset_locator import inset_axes
                axins = inset_axes(
                    ax,
                    width="3%",
                    height="30%",
                    loc='lower right',
                    bbox_to_anchor=(0.05, 0.05, 1, 1),
                    bbox_transform=ax.transAxes,
                    borderpad=0
                )
                fig.colorbar(scatter, cax=axins, label='Y')
                axins.yaxis.set_label_position('left')
            except:
                pass
            
        except Exception as e:
            ax.text(0.5, 0.5, f'Error:\n{str(e)}',
                   ha='center', va='center', fontsize=9, color='red',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
            ax.axis('off')

    # ==================== DIAGNÓSTICOS ====================

    def update_diagnostics(self):
        """Actualiza los gráficos de diagnóstico"""
        if self.model is None:
            for widget in self.diagnostics_container.winfo_children():
                widget.destroy()
            
            msg_label = ttk.Label(
                self.diagnostics_container,
                text="⚠️ No hay modelo calculado\n\nCalcule la regresión primero",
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
            self.plot_diagnostic_residuals_fitted(ax1, theme, fig)
            
            ax2 = fig.add_subplot(gs[0, 1])
            self.plot_diagnostic_qq(ax2, theme)
            
            ax3 = fig.add_subplot(gs[1, 0])
            self.plot_scale_location(ax3, theme, fig)
            
            ax4 = fig.add_subplot(gs[1, 1])
            self.plot_residuals_leverage(ax4, theme, fig)
            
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

    def plot_diagnostic_residuals_fitted(self, ax, theme, fig):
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
            
            fig.colorbar(scatter, ax=ax, label='|Residuo Std|')
            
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

    def plot_scale_location(self, ax, theme, fig):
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
            
            fig.colorbar(scatter, ax=ax, label='√|Residuo Std|')
            
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        except Exception as e:
            ax.text(0.5, 0.5, f'Error: {str(e)}', ha='center', va='center')
            ax.axis('off')

    def plot_residuals_leverage(self, ax, theme, fig):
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
            
            fig.colorbar(scatter, ax=ax, label="Cook's Distance")
            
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
        
        def    def create_diagnostics_tab(self):
        """Crea la pestaña de diagnósticos"""
        diag_tab = ttk.Frame(self.notebook)
        self.notebook.add(diag_tab, text="🔍 Diagnósticos")
        
        toolbar = ttk.Frame(diag_tab)
        toolbar.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Label(
            toolbar,
            text="🔬 Diagnósticos Avanzados del Modelo",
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
            bg='#FFD700',
            fg='#000000',
            activebackground='#FFA500',
            relief='raised',
            borderwidth=4,
            cursor='hand2',
            width=18,
            height=3
        )
        regression_btn.pack(side=tk.LEFT, padx=10)
        
        def on_enter(e):
            regression_btn['bg'] = '#FFA500'
            
        def on_leave(e):
            regression_btn['bg'] = '#FFD700'
            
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
                    f"Variables: {len(self.x_cols)} independientes\n\n"
                    f"💡 Revise las pestañas para ver gráficos y diagnósticos"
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
            if self.table and hasattr(self.table, 'model') and hasattr(self.table.model, 'df'):
                self.df = self.table.model.df.copy()
                
                for col in self.df.columns:
                    self.df[col] = pd.to_numeric(self.df[col], errors='coerce')
                
                self.df = self.df.dropna(how='all').reset_index(drop=True)
            
        except Exception as e:
            print(f"Error al actualizar datos: {e}")
            # No lanzar error, solo imprimir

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

    # ==================== GRÁFICOS MEJORADOS ====================

    def update_graphs(self):
        """Actualiza los gráficos de regresión multivariable"""
        if self.model is None:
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
        """Crea gráficos profesionales para regresión multivariable"""
        # Crear figura más grande para mejor visualización
        fig = Figure(figsize=(18, 14), dpi=100)
        fig.patch.set_facecolor(theme['plot_bg'])
        
        # Layout mejorado con más espacio
        gs = GridSpec(4, 3, figure=fig, hspace=0.4, wspace=0.35,
                     left=0.06, right=0.97, top=0.95, bottom=0.04)
        
        # 1. Matriz de correlación (primera fila, ocupa 2 columnas)
        ax1 = fig.add_subplot(gs[0, :2])
        self.plot_correlation_matrix(ax1, theme)
        
        # 2. Métricas del modelo (primera fila, última columna)
        ax_metrics = fig.add_subplot(gs[0, 2])
        self.plot_model_metrics(ax_metrics, theme)
        
        # 3. Valores reales vs predichos (segunda fila, primera columna)
        ax2 = fig.add_subplot(gs[1, 0])
        self.plot_actual_vs_predicted(ax2, theme, fig)
        
        # 4. Residuos vs Ajustados (segunda fila, segunda columna)
        ax3 = fig.add_subplot(gs[1, 1])
        self.plot_residuals_vs_fitted(ax3, theme, fig)
        
        # 5. Distribución de residuos (segunda fila, tercera columna)
        ax_resid = fig.add_subplot(gs[1, 2])
        self.plot_residuals_distribution(ax_resid, theme)
        
        # 6-11. Regresiones parciales (filas 3 y 4, 3 gráficos por fila)
        n_partial = min(6, len(self.x_cols))
        for i in range(n_partial):
            row = 2 + (i // 3)
            col = i % 3
            ax = fig.add_subplot(gs[row, col])
            self.plot_partial_regression(ax, theme, i, fig)
        
        # Título general mejorado
        r2 = self.model.rsquared
        r2_adj = self.model.rsquared_adj
        fig.suptitle(
            f'Análisis de Regresión Multivariable  |  R² = {r2:.4f}  |  R² Ajustado = {r2_adj:.4f}',
            fontsize=17,
            fontweight='bold',
            y=0.985,
            color=theme['primary']
        )
        
        return fig

    def plot_correlation_matrix(self, ax, theme):
        """Matriz de correlación mejorada"""
        try:
            corr_data = self.df[self.x_cols + [self.y_col]].corr()
            
            # Paleta de colores profesional
            cmap = sns.diverging_palette(250, 10, as_cmap=True)
            
            # Crear heatmap con mejor formato
            sns.heatmap(
                corr_data,
                annot=True,
                fmt='.2f',
                cmap=cmap,
                center=0,
                square=True,
                linewidths=1.5,
                linecolor='white',
                cbar_kws={
                    "shrink": 0.85,
                    "aspect": 20,
                    "pad": 0.02,
                    "label": "Coeficiente de Correlación"
                },
                ax=ax,
                vmin=-1,
                vmax=1,
                annot_kws={
                    'size': 9,
                    'weight': 'bold',
                    'color': 'black'
                }
            )
            
            # Mejorar etiquetas
            ax.set_title(
                'Matriz de Correlación de Variables',
                fontsize=14,
                fontweight='bold',
                pad=20,
                color=theme['primary']
            )
            
            # Rotar etiquetas para mejor legibilidad
            ax.set_xticklabels(
                ax.get_xticklabels(),
                rotation=45,
                ha='right',
                fontsize=10,
                fontweight='bold'
            )
            ax.set_yticklabels(
                ax.get_yticklabels(),
                rotation=0,
                fontsize=10,
                fontweight='bold'
            )
            
            # Resaltar la variable dependiente
            y_idx = list(corr_data.columns).index(self.y_col)
            
            # Agregar líneas para destacar la variable Y
            ax.axhline(y=y_idx, color='red', linewidth=2.5, alpha=0.6)
            ax.axhline(y=y_idx+1, color='red', linewidth=2.5, alpha=0.6)
            ax.axvline(x=y_idx, color='red', linewidth=2.5, alpha=0.6)
            ax.axvline(x=y_idx+1, color='red', linewidth=2.5, alpha=0.6)
            
        except Exception as e:
            ax.text(0.5, 0.5, f'Error al generar matriz:\n{str(e)}',
                   ha='center', va='center', fontsize=10, color='red')
            ax.axis('off')

    def plot_model_metrics(self, ax, theme):
        """Gráfico de métricas del modelo"""
        try:
            ax.axis('off')
            
            # Obtener métricas
            r2 = self.model.rsquared
            r2_adj = self.model.rsquared_adj
            n_obs = int(self.model.nobs)
            n_vars = len(self.x_cols)
            
            y_true = self.model.model.endog
            y_pred = self.model.fittedvalues
            mae = mean_absolute_error(y_true, y_pred)
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            
            try:
                aic = self.model.aic
                bic = self.model.bic
            except:
                aic = None
                bic = None
            
            # Crear cuadro de métricas
            metrics_text = "MÉTRICAS DEL MODELO\n" + "="*30 + "\n\n"
            metrics_text += f"Observaciones:     {n_obs}\n"
            metrics_text += f"Variables X:       {n_vars}\n\n"
            
            metrics_text += f"R²:                {r2:.6f}\n"
            metrics_text += f"R² Ajustado:       {r2_adj:.6f}\n\n"
            
            metrics_text += f"MAE:               {mae:.4f}\n"
            metrics_text += f"RMSE:              {rmse:.4f}\n\n"
            
            if aic is not None and bic is not None:
                metrics_text += f"AIC:               {aic:.2f}\n"
                metrics_text += f"BIC:               {bic:.2f}\n\n"
            
            try:
                f_stat = self.model.fvalue
                f_pval = self.model.f_pvalue
                metrics_text += f"F-statistic:       {f_stat:.4f}\n"
                metrics_text += f"Prob(F):           {f_pval:.6f}\n"
                
                if f_pval < 0.001:
                    metrics_text += "\n✓ Modelo significativo ***"
                elif f_pval < 0.05:
                    metrics_text += "\n✓ Modelo significativo *"
                else:
                    metrics_text += "\n⚠ Modelo no significativo"
            except:
                pass
            
            # Mostrar texto
            ax.text(
                0.5, 0.5,
                metrics_text,
                transform=ax.transAxes,
                fontsize=10,
                verticalalignment='center',
                horizontalalignment='center',
                family='monospace',
                fontweight='bold',
                bbox=dict(
                    boxstyle='round,pad=1',
                    facecolor='lightblue',
                    alpha=0.9,
                    edgecolor=theme['primary'],
                    linewidth=3
                )
            )
            
        except Exception as e:
            ax.text(0.5, 0.5, f'Error:\n{str(e)}', ha='center', va='center', color='red')

    def plot_actual_vs_predicted(self, ax, theme, fig):
        """Gráfico de valores reales vs predichos mejorado"""
        y_true = self.model.model.endog
        y_pred = self.model.fittedvalues
        
        # Calcular residuos para el color
        residuals = y_true - y_pred
        abs_residuals = np.abs(residuals)
        
        # Scatter con gradiente de color según magnitud del error
        scatter = ax.scatter(
            y_true, y_pred,
            alpha=0.7,
            s=90,
            c=abs_residuals,
            cmap='YlOrRd',
            edgecolors='black',
            linewidths=1.2,
            zorder=3
        )
        
        # Línea de predicción perfecta
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        ax.plot(
            [min_val, max_val], [min_val, max_val],
            'b--',
            linewidth=3,
            label='Predicción Perfecta',
            zorder=2,
            alpha=0.7
        )
        
        # Banda de confianza
        margin = (max_val - min_val) * 0.05
        ax.fill_between(
            [min_val, max_val],
            [min_val - margin, max_val - margin],
            [min_val + margin, max_val + margin],
            alpha=0.15,
            color='blue',
            label='±5% Banda',
            zorder=1
        )
        
        # Configuración de ejes
        ax.set_xlabel('Valores Reales', fontsize=11, fontweight='bold', color=theme['fg'])
        ax.set_ylabel('Valores Predichos', fontsize=11, fontweight='bold', color=theme['fg'])
        ax.set_title(
            'Valores Reales vs Predichos',
            fontsize=13,
            fontweight='bold',
            pad=15,
            color=theme['primary']
        )
        
        # Grid mejorado
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8, color=theme['grid'])
        ax.set_axisbelow(True)
        
        # Leyenda
        ax.legend(loc='upper left', fontsize=9, framealpha=0.9)
        
        # Métricas en el gráfico
        r2 = self.model.rsquared
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        
        metrics_text = (
            f'R² = {r2:.4f}\n'
            f'MAE = {mae:.4f}\n'
            f'RMSE = {rmse:.4f}'
        )
        
        props = dict(
            boxstyle='round,pad=0.8',
            facecolor='lightblue',
            alpha=0.9,
            edgecolor=theme['primary'],
            linewidth=2
        )
        
        ax.text(
            0.98, 0.02,
            metrics_text,
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment='bottom',
            horizontalalignment='right',
            bbox=props,
            fontweight='bold',
            family='monospace'
        )
        
        # Colorbar con figura correcta
        fig.colorbar(scatter, ax=ax, label='Error Absoluto', pad=0.02)
        
        # Spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        for spine in ['left', 'bottom']:
            ax.spines[spine].set_linewidth(1.5)
            ax.spines[spineimport tkinter as tk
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
    Analizador de Regresión Multivariable - Versión Corregida
    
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
        self.root.title("📊 Analizador de Regresión Multivariable Pro")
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
            text="📊 Analizador de Regresión Multivariable Pro",
            font=('Segoe UI', self.scale(28), 'bold'),
            foreground=theme['primary']
        )
        title.pack()
        
        subtitle = ttk.Label(
            header_frame,
            text="Análisis completo con visualizaciones profesionales y diagnósticos avanzados",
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
            text="Variables Independientes (X):",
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
            text="Variable Dependiente (Y):",
            font=('Segoe UI', self.scale(12), 'bold')
        ).pack(anchor='w', pady=5)
        
        ttk.Label(
            y_frame,
            text=f"• {self.y_col}",
            font=('Segoe UI', self.scale(10))
        ).pack(anchor='w', padx=20)

        # Características destacadas
        features_frame = ttk.LabelFrame(main_frame, text="Características Destacadas", padding=15)
        features_frame.pack(fill=tk.X, pady=10)
        
        features = [
            "✨ Gráficos profesionales de alta calidad",
            "📊 Matriz de correlación interactiva",
            "🎯 6 gráficos de regresión parcial",
            "🔍 Diagnósticos automáticos del modelo",
            "📈 Tests estadísticos integrados",
            "💾 Exportación completa de resultados"
        ]
        
        features_text = "\n".join(features)
        ttk.Label(
            features_frame,
            text=features_text,
            font=('Segoe UI', self.scale(10)),
            justify=tk.LEFT
        ).pack(anchor='w', padx=10)

        # Botón para comenzar
        btn_frame = ttk.Frame(main_frame)
        btn_frame.pack(pady=30)
        
        ttk.Button(
            btn_frame,
            text="🚀 Comenzar Análisis",
            command=self.setup_workspace,
            style='Primary.TButton'
        ).pack(side=tk.LEFT, padx=5)
        
        ttk.Button(
            btn_frame,
            text="📚 Ver Guía",
            command=self.show_quick_guide,
            style='Secondary.TButton'
        ).pack(side=tk.LEFT, padx=5)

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
            f"📊 Vea resultados en las pestañas\n\n"
            f"💡 Tip: Use 'Cargar Ejemplo' del menú Ayuda"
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
            text="📊 Visualizaciones Profesionales de Regresión",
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