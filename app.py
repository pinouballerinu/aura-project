import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize, Bounds
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Configurazione pagina
st.set_page_config(
    page_title="Portfolio ETF Optimizer",
    page_icon="📊",
    layout="wide"
)

# CSS personalizzato
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .metric-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

class MarkowitzPortfolio:
    """Ottimizzatore di portafoglio secondo il modello di Markowitz."""
    
    def __init__(self, tickers, start_date='2022-01-01', end_date=None,
                 min_weight=0.01, risk_free_rate=0.02, max_concentration=0.25):
        self.tickers = [t.upper() for t in tickers]
        self.n_assets = len(tickers)
        self.start_date = start_date
        self.end_date = end_date if end_date else datetime.today().strftime('%Y-%m-%d')
        self.min_weight = min_weight
        self.max_weight = 1.0 - (self.n_assets - 1) * min_weight
        self.max_concentration = max_concentration
        self.risk_free_rate = risk_free_rate
        
        self.data = None
        self.returns = None
        self.mean_returns = None
        self.cov_matrix = None
        self.annual_returns_df = None
        
        self.optimal_weights = None
        self.optimal_return = None
        self.optimal_volatility = None
        self.optimal_sharpe = None
        
        self.rp_weights = None
        self.rp_return = None
        self.rp_volatility = None
        self.rp_sharpe = None
        
        self.benchmark_data = None
        self.benchmark_return = None
        self.benchmark_volatility = None
        self.benchmark_sharpe = None
        self.benchmark_annual_returns_df = None
        
        self.frontier_returns = None
        self.frontier_volatilities = None
        self.frontier_sharpes = None

    def _download_from_yahoo(self, ticker):
        """Download da Yahoo Finance"""
        try:
            etf = yf.Ticker(ticker)
            data = etf.history(period="max", auto_adjust=True)
            if data.empty or len(data) < 10:
                return None
            return data
        except:
            return None

    def _download_from_yahoo_variants(self, ticker):
        """Download con varianti ticker europee"""
        variants = [
            ticker, f"{ticker}.L", f"{ticker}.DE", f"{ticker}.MI",
            f"{ticker}.PA", f"{ticker}.AS", f"{ticker}.SW",
            f"{ticker}.BR", f"{ticker}.MC", f"{ticker}.LS"
        ]
        
        for variant in variants:
            try:
                etf = yf.Ticker(variant)
                data = etf.history(period="max", auto_adjust=True)
                if not data.empty and len(data) >= 10:
                    return data
            except:
                continue
        return None

    def download_data(self):
        """Scarica dati storici e calcola rendimenti annui reali"""
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        all_data_daily = {}
        failed_tickers = []
        
        download_methods = [
            ("Yahoo Finance", self._download_from_yahoo),
            ("Yahoo Finance (varianti)", self._download_from_yahoo_variants),
        ]
        
        for i, ticker in enumerate(self.tickers):
            progress = (i + 1) / self.n_assets
            progress_bar.progress(progress)
            status_text.text(f"Scaricamento {ticker} ({i+1}/{self.n_assets})...")
            
            data_found = False
            
            for source_name, download_method in download_methods:
                try:
                    data = download_method(ticker)
                    
                    if data is not None and not data.empty and len(data) >= 10:
                        data = data[data.index >= self.start_date]
                        if self.end_date:
                            data = data[data.index <= self.end_date]
                        
                        if len(data) >= 10 and 'Close' in data.columns:
                            all_data_daily[ticker] = data['Close']
                            data_found = True
                            break
                except:
                    continue
            
            if not data_found:
                failed_tickers.append(ticker)
        
        progress_bar.empty()
        status_text.empty()
        
        if failed_tickers:
            st.warning(f"⚠️ ETF non trovati: {', '.join(failed_tickers)}")
            self.tickers = [t for t in self.tickers if t not in failed_tickers]
            self.n_assets = len(self.tickers)
        
        if len(all_data_daily) < 2:
            st.error("❌ Servono almeno 2 ETF con dati validi!")
            return False
        
        # Interpolazione
        df_daily = pd.DataFrame(all_data_daily)
        df_interpolated = df_daily.fillna(method='ffill', limit=5)
        df_interpolated = df_interpolated.fillna(method='bfill', limit=5)
        df_interpolated = df_interpolated.interpolate(method='linear', limit=10, limit_direction='both')
        df_interpolated = df_interpolated.dropna()
        
        # Calcolo rendimenti annui
        df_interpolated['Year'] = df_interpolated.index.year
        annual_returns = {}
        
        for ticker in self.tickers:
            ticker_annual_returns = []
            for year in sorted(df_interpolated['Year'].unique()):
                year_data = df_interpolated[df_interpolated['Year'] == year][ticker]
                if len(year_data) >= 2:
                    annual_return = (year_data.iloc[-1] / year_data.iloc[0] - 1) * 100
                    ticker_annual_returns.append(annual_return)
            annual_returns[ticker] = ticker_annual_returns
        
        self.annual_returns_df = pd.DataFrame(annual_returns)
        self.mean_returns = self.annual_returns_df.mean()
        
        # Matrice covarianza
        df_weekly = df_interpolated.drop('Year', axis=1).resample('W').last().dropna()
        weekly_returns = df_weekly.pct_change().dropna() * 100
        self.cov_matrix = weekly_returns.cov() * 52
        
        self.data = df_weekly
        self.returns = weekly_returns
        
        # Download benchmark
        self._download_benchmark()
        
        return True

    def _download_benchmark(self):
        """Scarica benchmark IXIC"""
        try:
            ixic = yf.Ticker("^IXIC")
            benchmark_data = ixic.history(start=self.start_date, end=self.end_date, auto_adjust=True)
            
            if benchmark_data.empty:
                return False
            
            benchmark_data = benchmark_data['Close'].fillna(method='ffill', limit=5)
            benchmark_data = benchmark_data.fillna(method='bfill', limit=5)
            benchmark_data = benchmark_data.interpolate(method='linear', limit=10, limit_direction='both')
            benchmark_data = benchmark_data.dropna()
            
            df_bench = pd.DataFrame({'IXIC': benchmark_data})
            df_bench['Year'] = df_bench.index.year
            
            ixic_annual_returns = []
            for year in sorted(df_bench['Year'].unique()):
                year_data = df_bench[df_bench['Year'] == year]['IXIC']
                if len(year_data) >= 2:
                    annual_return = (year_data.iloc[-1] / year_data.iloc[0] - 1) * 100
                    ixic_annual_returns.append(annual_return)
            
            self.benchmark_return = np.mean(ixic_annual_returns)
            
            df_bench_weekly = df_bench.drop('Year', axis=1).resample('W').last().dropna()
            weekly_returns_bench = df_bench_weekly.pct_change().dropna() * 100
            benchmark_variance = weekly_returns_bench.var().values[0] * 52
            self.benchmark_volatility = np.sqrt(benchmark_variance)
            self.benchmark_sharpe = (self.benchmark_return - self.risk_free_rate * 100) / self.benchmark_volatility
            
            self.benchmark_data = benchmark_data
            return True
            
        except Exception as e:
            return False

    def portfolio_stats(self, weights):
        """Calcola statistiche portafoglio"""
        portfolio_return = np.sum(weights * self.mean_returns)
        portfolio_variance = np.dot(weights.T, np.dot(self.cov_matrix, weights))
        portfolio_volatility = np.sqrt(portfolio_variance)
        sharpe_ratio = (portfolio_return - self.risk_free_rate * 100) / portfolio_volatility
        return portfolio_return, portfolio_volatility, sharpe_ratio

    def negative_sharpe(self, weights):
        """Funzione obiettivo per ottimizzazione"""
        return -self.portfolio_stats(weights)[2]

    def optimize_max_sharpe(self):
        """Ottimizza portafoglio Max Sharpe"""
        initial_weights = np.array([1.0/self.n_assets] * self.n_assets)
        constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}
        bounds = Bounds(
            lb=[self.min_weight] * self.n_assets,
            ub=[self.max_weight] * self.n_assets
        )
        
        result = minimize(
            fun=self.negative_sharpe,
            x0=initial_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 1000, 'ftol': 1e-9}
        )
        
        self.optimal_weights = result.x
        self.optimal_return, self.optimal_volatility, self.optimal_sharpe = \
            self.portfolio_stats(self.optimal_weights)
        
        return self.optimal_weights

    def optimize_risk_parity(self):
        """Ottimizza portafoglio Risk Parity"""
        def risk_parity_objective(weights):
            portfolio_vol = np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix, weights)))
            if portfolio_vol < 1e-10:
                return 1e10
            marginal_contrib = self.cov_matrix @ weights
            risk_contrib = weights * marginal_contrib / portfolio_vol
            target_risk = portfolio_vol / self.n_assets
            return np.sum((risk_contrib - target_risk) ** 2)
        
        vols = np.sqrt(np.diag(self.cov_matrix))
        inv_vols = 1 / vols
        initial_weights = inv_vols / inv_vols.sum()
        
        constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}
        bounds = Bounds(
            lb=[self.min_weight] * self.n_assets,
            ub=[self.max_concentration] * self.n_assets
        )
        
        result = minimize(
            fun=risk_parity_objective,
            x0=initial_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 1000, 'ftol': 1e-9}
        )
        
        self.rp_weights = result.x
        self.rp_return, self.rp_volatility, self.rp_sharpe = \
            self.portfolio_stats(self.rp_weights)
        
        return self.rp_weights

    def compute_efficient_frontier(self, n_points=100):
        """Calcola frontiera efficiente"""
        min_ret = self.mean_returns.min()
        max_ret = self.mean_returns.max()
        target_returns = np.linspace(min_ret, max_ret, n_points)
        
        frontier_vols = []
        frontier_rets = []
        frontier_sharpes = []
        
        for target_ret in target_returns:
            constraints = [
                {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},
                {'type': 'eq', 'fun': lambda w: np.sum(w * self.mean_returns) - target_ret}
            ]
            
            bounds = Bounds(
                lb=[self.min_weight] * self.n_assets,
                ub=[self.max_weight] * self.n_assets
            )
            
            result = minimize(
                fun=lambda w: np.sqrt(np.dot(w.T, np.dot(self.cov_matrix, w))),
                x0=np.array([1.0/self.n_assets] * self.n_assets),
                method='SLSQP',
                bounds=bounds,
                constraints=constraints,
                options={'maxiter': 500, 'ftol': 1e-8}
            )
            
            if result.success:
                ret, vol, sharpe = self.portfolio_stats(result.x)
                frontier_rets.append(ret)
                frontier_vols.append(vol)
                frontier_sharpes.append(sharpe)
        
        self.frontier_returns = np.array(frontier_rets)
        self.frontier_volatilities = np.array(frontier_vols)
        self.frontier_sharpes = np.array(frontier_sharpes)

    def plot_efficient_frontier(self):
        """Visualizza frontiera efficiente"""
        if self.frontier_returns is None:
            self.compute_efficient_frontier()
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        scatter = ax.scatter(self.frontier_volatilities, self.frontier_returns,
                           c=self.frontier_sharpes, cmap='viridis',
                           s=50, alpha=0.6, edgecolors='black', linewidth=0.5)
        
        ax.scatter(self.optimal_volatility, self.optimal_return,
                  c='red', s=500, marker='*', edgecolors='black',
                  linewidth=2, label='Max Sharpe', zorder=10)
        
        if self.rp_weights is not None:
            ax.scatter(self.rp_volatility, self.rp_return,
                      c='orange', s=500, marker='D', edgecolors='black',
                      linewidth=2, label='Risk Parity', zorder=10)
        
        if self.benchmark_return is not None:
            ax.scatter(self.benchmark_volatility, self.benchmark_return,
                      c='purple', s=400, marker='s', edgecolors='black',
                      linewidth=2, label='IXIC', zorder=10)
        
        individual_vols = np.sqrt(np.diag(self.cov_matrix))
        ax.scatter(individual_vols, self.mean_returns.values,
                  c='gray', s=100, marker='o', alpha=0.5,
                  edgecolors='black', linewidth=1, label='ETF Individuali')
        
        ax.set_title('Frontiera Efficiente', fontsize=16, fontweight='bold')
        ax.set_xlabel('Volatilità Annua (%)', fontsize=12)
        ax.set_ylabel('Rendimento Annuo Atteso (%)', fontsize=12)
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.colorbar(scatter, ax=ax, label='Sharpe Ratio')
        
        return fig

    def plot_allocation_comparison(self):
        """Confronta allocazioni"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Max Sharpe
        sorted_indices = np.argsort(self.optimal_weights)[::-1]
        sorted_tickers = [self.tickers[i] for i in sorted_indices]
        sorted_weights = self.optimal_weights[sorted_indices]
        
        ax1.barh(sorted_tickers, sorted_weights * 100, color='#2ecc71', edgecolor='black')
        ax1.set_xlabel('Peso (%)', fontweight='bold')
        ax1.set_title(f'MAX SHARPE\nSharpe: {self.optimal_sharpe:.3f}', fontweight='bold')
        ax1.grid(axis='x', alpha=0.3)
        
        # Risk Parity
        sorted_indices_rp = np.argsort(self.rp_weights)[::-1]
        sorted_tickers_rp = [self.tickers[i] for i in sorted_indices_rp]
        sorted_weights_rp = self.rp_weights[sorted_indices_rp]
        
        ax2.barh(sorted_tickers_rp, sorted_weights_rp * 100, color='#f39c12', edgecolor='black')
        ax2.set_xlabel('Peso (%)', fontweight='bold')
        ax2.set_title(f'RISK PARITY\nSharpe: {self.rp_sharpe:.3f}', fontweight='bold')
        ax2.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        return fig

    def plot_correlation_matrix(self):
        """Matrice correlazione"""
        corr_matrix = self.returns.corr()
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                   center=0, square=True, linewidths=1, ax=ax, vmin=-1, vmax=1)
        
        ax.set_title('Matrice di Correlazione', fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig


# ==================== INTERFACCIA STREAMLIT ====================

def main():
    st.markdown('<p class="main-header">📊 Portfolio ETF Optimizer</p>', unsafe_allow_html=True)
    st.markdown("### Ottimizzazione portafoglio con Markowitz e Risk Parity")
    
    # Sidebar - Parametri
    st.sidebar.header("⚙️ Configurazione")
    
    # Input ETF
    st.sidebar.subheader("📈 ETF da analizzare")
    default_etfs = "SXLK, XDWT, CSNDX, WTEC, NQSE, XAIX, WTAI, XNGI, CHIP, SEME, SMH, XMOV, ESIT, CTEK, HNSC"
    etf_input = st.sidebar.text_area(
        "Inserisci ticker ETF (separati da virgola)",
        value=default_etfs,
        height=100
    )
    
    # Date
    col1, col2 = st.sidebar.columns(2)
    with col1:
        start_date = st.date_input("Data inizio", value=pd.to_datetime("2022-01-01"))
    with col2:
        end_date = st.date_input("Data fine", value=datetime.today())
    
    # Parametri ottimizzazione
    st.sidebar.subheader("🎯 Parametri")
    min_weight = st.sidebar.slider("Peso minimo per ETF (%)", 0.5, 10.0, 1.0, 0.5) / 100
    max_concentration = st.sidebar.slider("Concentrazione max Risk Parity (%)", 10, 50, 25, 5) / 100
    risk_free_rate = st.sidebar.slider("Tasso risk-free (%)", 0.0, 10.0, 3.7, 0.1) / 100
    
    # Bottone ottimizzazione
    optimize_button = st.sidebar.button("🚀 Ottimizza Portafoglio", type="primary")
    
    # Main content
    if optimize_button:
        tickers = [t.strip().upper() for t in etf_input.split(',')]
        
        if len(tickers) < 2:
            st.error("❌ Inserisci almeno 2 ETF")
            return
        
        with st.spinner("⏳ Download dati ed ottimizzazione in corso..."):
            try:
                # Inizializza optimizer
                optimizer = MarkowitzPortfolio(
                    tickers=tickers,
                    start_date=start_date.strftime('%Y-%m-%d'),
                    end_date=end_date.strftime('%Y-%m-%d'),
                    min_weight=min_weight,
                    risk_free_rate=risk_free_rate,
                    max_concentration=max_concentration
                )
                
                # Download dati
                if not optimizer.download_data():
                    st.error("❌ Errore nel download dei dati")
                    return
                
                # Ottimizzazioni
                optimizer.optimize_max_sharpe()
                optimizer.optimize_risk_parity()
                optimizer.compute_efficient_frontier()
                
                st.success("✅ Ottimizzazione completata!")
                
                # Tabs per risultati
                tab1, tab2, tab3, tab4, tab5 = st.tabs([
                    "📊 Metriche", "📈 Frontiera Efficiente", 
                    "💼 Allocazioni", "🔗 Correlazioni", "📋 Dati"
                ])
                
                with tab1:
                    st.subheader("Confronto Strategie")
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Max Sharpe - Rendimento", f"{optimizer.optimal_return:.2f}%")
                        st.metric("Max Sharpe - Volatilità", f"{optimizer.optimal_volatility:.2f}%")
                        st.metric("Max Sharpe - Sharpe Ratio", f"{optimizer.optimal_sharpe:.3f}")
                    
                    with col2:
                        st.metric("Risk Parity - Rendimento", f"{optimizer.rp_return:.2f}%")
                        st.metric("Risk Parity - Volatilità", f"{optimizer.rp_volatility:.2f}%")
                        st.metric("Risk Parity - Sharpe Ratio", f"{optimizer.rp_sharpe:.3f}")
                    
                    with col3:
                        if optimizer.benchmark_return:
                            st.metric("IXIC - Rendimento", f"{optimizer.benchmark_return:.2f}%")
                            st.metric("IXIC - Volatilità", f"{optimizer.benchmark_volatility:.2f}%")
                            st.metric("IXIC - Sharpe Ratio", f"{optimizer.benchmark_sharpe:.3f}")
                    
                    # Tabella comparativa
                    st.subheader("Tabella Comparativa")
                    comparison_df = pd.DataFrame({
                        'Strategia': ['Max Sharpe', 'Risk Parity', 'IXIC'],
                        'Rendimento (%)': [optimizer.optimal_return, optimizer.rp_return, 
                                          optimizer.benchmark_return if optimizer.benchmark_return else 0],
                        'Volatilità (%)': [optimizer.optimal_volatility, optimizer.rp_volatility,
                                          optimizer.benchmark_volatility if optimizer.benchmark_volatility else 0],
                        'Sharpe Ratio': [optimizer.optimal_sharpe, optimizer.rp_sharpe,
                                        optimizer.benchmark_sharpe if optimizer.benchmark_sharpe else 0]
                    })
                    st.dataframe(comparison_df, use_container_width=True)
                
                with tab2:
                    st.subheader("Frontiera Efficiente")
                    fig = optimizer.plot_efficient_frontier()
                    st.pyplot(fig)
                
                with tab3:
                    st.subheader("Confronto Allocazioni")
                    fig = optimizer.plot_allocation_comparison()
                    st.pyplot(fig)
                    
                    # Tabelle allocazioni
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.write("**Max Sharpe**")
                        weights_df = pd.DataFrame({
                            'ETF': optimizer.tickers,
                            'Peso (%)': optimizer.optimal_weights * 100
                        }).sort_values('Peso (%)', ascending=False)
                        st.dataframe(weights_df, use_container_width=True)
                    
                    with col2:
                        st.write("**Risk Parity**")
                        weights_df_rp = pd.DataFrame({
                            'ETF': optimizer.tickers,
                            'Peso (%)': optimizer.rp_weights * 100
                        }).sort_values('Peso (%)', ascending=False)
                        st.dataframe(weights_df_rp, use_container_width=True)
                
                with tab4:
                    st.subheader("Matrice di Correlazione")
                    fig = optimizer.plot_correlation_matrix()
                    st.pyplot(fig)
                
                with tab5:
                    st.subheader("Rendimenti Annui per Anno")
                    st.dataframe(optimizer.annual_returns_df, use_container_width=True)
                    
                    st.subheader("Statistiche ETF")
                    stats_df = pd.DataFrame({
                        'ETF': optimizer.tickers,
                        'Rendimento Medio (%)': optimizer.mean_returns.values,
                        'Volatilità (%)': np.sqrt(np.diag(optimizer.cov_matrix))
                    }).sort_values('Rendimento Medio (%)', ascending=False)
                    st.dataframe(stats_df, use_container_width=True)
                
                # Download risultati
                st.sidebar.markdown("---")
                st.sidebar.subheader("💾 Download")
                
                results_df = pd.DataFrame({
                    'ETF': optimizer.tickers,
                    'MaxSharpe_Peso_%': optimizer.optimal_weights * 100,
                    'RiskParity_Peso_%': optimizer.rp_weights * 100,
                    'Rendimento_Annuo_%': optimizer.mean_returns.values,
                    'Volatilita_%': np.sqrt(np.diag(optimizer.cov_matrix))
                })
                
                csv = results_df.to_csv(index=False)
                st.sidebar.download_button(
                    label="📥 Scarica CSV",
                    data=csv,
                    file_name="portfolio_results.csv",
                    mime="text/csv"
                )
                
            except Exception as e:
                st.error(f"❌ Errore: {str(e)}")
                st.exception(e)
    
    else:
        # Schermata iniziale
        st.info("👈 Configura i parametri nella sidebar e clicca su **Ottimizza Portafoglio**")
        
        st.markdown("""
        ### 🎯 Funzionalità
        
        Questo strumento ottimizza il tuo portafoglio ETF usando due strategie:
        
        1. **Max Sharpe Ratio** (Markowitz classico)
           - Massimizza il rendimento per unità di rischio
           - Concentra il capitale sui migliori asset
        
        2. **Risk Parity**
           - Ogni asset contribuisce ugualmente al rischio
           - Distribuzione più equilibrata
        
        ### 📊 Output
        - Frontiera efficiente
        - Allocazioni ottimali
        - Metriche di performance
        - Confronto con benchmark IXIC (Nasdaq)
        - Matrice di correlazione
        """)


if __name__ == "__main__":
    main()