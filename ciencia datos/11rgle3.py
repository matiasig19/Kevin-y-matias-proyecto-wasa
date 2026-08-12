# CORRECCIONES PARA EL ANALIZADOR DE REGRESIÓN

# ============================================
# 1. IMPORTACIONES COMPLETAS (AL INICIO DEL ARCHIVO)
# ============================================
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes  # AGREGAR ESTA
from pandastable import Table, config
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import ValueWarning
from statsmodels.stats.outliers_influence import variance_inflation_factor
import warnings
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy import stats  # AGREGAR ESTA
from scipy.stats import norm, gaussian_kde, shapiro, pearsonr  # AGREGAR ESTA

# ============================================
# 2. MOVER export_results DENTRO DE LA CLASE
# ============================================
# Este método debe estar DENTRO de la clase RegressionAnalyzerPro
# NO después de main()

class RegressionAnalyzerPro:
    # ... resto del código ...
    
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

# ============================================
# 3. CORRECCIÓN EN plot_partial_regression
# ============================================
    def plot_partial_regression(self, ax, theme, var_index):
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
            
            # Scatter plot
            scatter = ax.scatter(
                x_resid, y_resid,
                alpha=0.7, s=70,
                c=y_resid, cmap='viridis',
                edgecolors='white', linewidths=1.2,
                zorder=3
            )
            
            # Línea de regresión
            partial_model = sm.OLS(y_resid, sm.add_constant(x_resid)).fit()
            x_line = np.linspace(x_resid.min(), x_resid.max(), 100)
            y_line = partial_model.params[0] + partial_model.params[1] * x_line
            
            ax.plot(
                x_line, y_line,
                color='red', linewidth=3,
                label='Regresión Parcial',
                zorder=2, alpha=0.8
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
                    alpha=0.2, color='red',
                    label='IC 95%', zorder=1
                )
            except:
                pass
            
            # Configuración
            ax.set_xlabel(f'{x_var} (Residuos)', fontsize=10, fontweight='bold')
            ax.set_ylabel(f'{self.y_col} (Residuos)', fontsize=10, fontweight='bold')
            
            # Obtener coeficiente y p-value
            full_coef = self.model.params.get(x_var, 0)
            p_val = partial_model.pvalues[1]
            
            # Significancia
            sig_stars = ""
            if p_val < 0.001:
                sig_stars = "***"
            elif p_val < 0.01:
                sig_stars = "**"
            elif p_val < 0.05:
                sig_stars = "*"
            
            # Título
            ax.set_title(
                f'{x_var}',
                fontsize=11, fontweight='bold',
                pad=12, color=theme['primary']
            )
            
            # Cuadro de estadísticas
            stats_text = (
                f'β = {full_coef:.4f} {sig_stars}\n'
                f'p = {p_val:.4f}\n'
                f'R²ₚ = {partial_model.rsquared:.3f}'
            )
            
            # Color según significancia
            if p_val < 0.05:
                box_color = '#90EE90'  # Verde
            elif p_val < 0.1:
                box_color = '#FFE4B5'  # Amarillo
            else:
                box_color = '#FFB6C1'  # Rosa
            
            props = dict(
                boxstyle='round,pad=0.6',
                facecolor=box_color,
                alpha=0.85,
                edgecolor=theme['primary'],
                linewidth=2
            )
            
            ax.text(
                0.97, 0.97, stats_text,
                transform=ax.transAxes,
                fontsize=9,
                verticalalignment='top',
                horizontalalignment='right',
                bbox=props,
                fontweight='bold',
                family='monospace'
            )
            
            # Leyenda
            ax.legend(loc='upper left', fontsize=8, framealpha=0.9)
            
            # Grid
            ax.grid(True, alpha=0.25, linestyle='--', linewidth=0.8)
            ax.set_axisbelow(True)
            
            # Líneas en cero
            ax.axhline(y=0, color='gray', linestyle=':', linewidth=1.5, alpha=0.5)
            ax.axvline(x=0, color='gray', linestyle=':', linewidth=1.5, alpha=0.5)
            
            # Spines
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            
            # Colorbar CORREGIDO - usar ax.figure en lugar de plt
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
                ax.figure.colorbar(scatter, cax=axins, label='Y')
                axins.yaxis.set_label_position('left')
            except Exception as e:
                # Si falla el colorbar, continuar sin él
                pass
                
        except Exception as e:
            ax.text(0.5, 0.5, f'Error:\n{str(e)}',
                   ha='center', va='center', fontsize=9, color='red',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
            ax.axis('off')

