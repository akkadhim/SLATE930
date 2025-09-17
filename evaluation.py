import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, wasserstein_distance, chi2_contingency
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import warnings
warnings.filterwarnings('ignore')

class PaperEvaluationSuite:
    def __init__(self, real_file, synthetic_file, model_name="CTGAN", ignore_cols=None):
        """
        Initialize evaluation.
        
        Args:
            real_file (str): Path to real dataset
            synthetic_file (str): Path to synthetic dataset
            model_name (str): Name of the model (CTGAN, CTGAN-TM, etc.)
            ignore_cols (list|None): Columns to drop from both real and synthetic before evaluation
        """
        self.real_df = pd.read_csv(real_file)
        self.synt_df = pd.read_csv(synthetic_file)
        self.model_name = model_name

        if ignore_cols:
            drop_real = [c for c in ignore_cols if c in self.real_df.columns]
            drop_synt = [c for c in ignore_cols if c in self.synt_df.columns]
            if drop_real:
                self.real_df = self.real_df.drop(columns=drop_real)
            if drop_synt:
                self.synt_df = self.synt_df.drop(columns=drop_synt)

        # Infer feature types AFTER optional dropping
        self.numerical_features = self.real_df.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_features = self.real_df.select_dtypes(include=['object']).columns.tolist()
        
        plt.style.use('default')
        sns.set_palette("Set2")
        plt.rcParams.update({
            'font.size': 12,
            'font.family': 'serif',
            'figure.dpi': 300,
            'savefig.dpi': 300,
            'savefig.bbox': 'tight'
        })
    
    def utility_score(self, target_col=None, test_size=0.3):
        """Calculate ML utility (TSTR) using comparable test set.
        Args:
            target_col (str|None): Explicit target; if None skip utility.
        """
        if target_col is None:
            return None
        if target_col not in self.real_df.columns:
            return None

        feature_cols = [c for c in self.real_df.columns if c != target_col]

        real_encoded = self.real_df.copy()
        synt_encoded = self.synt_df.copy()

        # Fit encoders ONLY on real training candidates to avoid leakage
        cat_features = [c for c in self.categorical_features if c != target_col]
        encoders = {}
        for col in cat_features:
            le = LabelEncoder()
            le.fit(real_encoded[col].astype(str))
            real_encoded[col] = le.transform(real_encoded[col].astype(str))
            # Unknown categories in synthetic mapped to -1 then set to new code
            synt_encoded[col] = synt_encoded[col].astype(str).map(
                lambda v: le.transform([v])[0] if v in le.classes_ else -1
            )
            encoders[col] = le

        # Target encoding (fit on real only)
        t_le = LabelEncoder()
        real_encoded[target_col] = t_le.fit_transform(real_encoded[target_col].astype(str))
        # Map synthetic target; unknown mapped to -1 and rows dropped
        synt_encoded[target_col] = synt_encoded[target_col].astype(str).map(
            lambda v: t_le.transform([v])[0] if v in t_le.classes_ else -1
        )
        synt_encoded = synt_encoded[synt_encoded[target_col] != -1]

        X_real = real_encoded[feature_cols]
        y_real = real_encoded[target_col]

        from sklearn.model_selection import StratifiedShuffleSplit
        sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=42)
        train_idx, test_idx = next(sss.split(X_real, y_real))
        X_train_real, X_test_real = X_real.iloc[train_idx], X_real.iloc[test_idx]
        y_train_real, y_test_real = y_real.iloc[train_idx], y_real.iloc[test_idx]

        # TSTR: train on synthetic, test on SAME test split of real
        X_synt = synt_encoded[feature_cols]
        y_synt = synt_encoded[target_col]

        rf_synt = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
        rf_real = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)

        rf_synt.fit(X_synt, y_synt)
        rf_real.fit(X_train_real, y_train_real)

        from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

        y_pred_tstr = rf_synt.predict(X_test_real)
        y_pred_baseline = rf_real.predict(X_test_real)

        tstr_acc = accuracy_score(y_test_real, y_pred_tstr)
        base_acc = accuracy_score(y_test_real, y_pred_baseline)
        tstr_bal = balanced_accuracy_score(y_test_real, y_pred_tstr)
        base_bal = balanced_accuracy_score(y_test_real, y_pred_baseline)
        tstr_f1 = f1_score(y_test_real, y_pred_tstr, average='macro')
        base_f1 = f1_score(y_test_real, y_pred_baseline, average='macro')

        return {
            'TSTR_Accuracy': tstr_acc,
            'Baseline_Accuracy': base_acc,
            'TSTR_Balanced_Acc': tstr_bal,
            'Baseline_Balanced_Acc': base_bal,
            'TSTR_F1_Macro': tstr_f1,
            'Baseline_F1_Macro': base_f1,
            'Utility_Ratio_Acc': tstr_acc / base_acc if base_acc else 0,
            'Utility_Ratio_Bal': tstr_bal / base_bal if base_bal else 0,
            'Utility_Ratio_F1': tstr_f1 / base_f1 if base_f1 else 0
        }
    
    def statistical_similarity_scores(self, normalize_numeric=True):
        """Return raw distances plus optional normalized similarity."""
        scores = {}
        ks_raw = []
        wd_raw = []
        for col in self.numerical_features:
            real = self.real_df[col].dropna()
            synt = self.synt_df[col].dropna()
            if real.empty or synt.empty:
                continue
            ks_stat, _ = ks_2samp(real, synt)
            ks_raw.append(ks_stat)
            wd = wasserstein_distance(real, synt)
            if normalize_numeric:
                scale = np.std(real) if np.std(real) > 0 else 1
                wd /= scale
            wd_raw.append(wd)
        if ks_raw:
            scores['KS_Mean'] = float(np.mean(ks_raw))
        if wd_raw:
            scores['Wasserstein_Mean'] = float(np.mean(wd_raw))
        # Provide similarity transforms (optional)
        if ks_raw:
            scores['KS_Similarity'] = 1 - scores['KS_Mean']
        if wd_raw:
            scores['Wasserstein_Similarity'] = 1 - (scores['Wasserstein_Mean'] / (1 + scores['Wasserstein_Mean']))
        # Categorical JS distance
        js_dists = []
        for col in self.categorical_features:
            r = self.real_df[col].astype(str).value_counts(normalize=True)
            s = self.synt_df[col].astype(str).value_counts(normalize=True)
            cats = r.index.union(s.index)
            jsd = jensenshannon(r.reindex(cats, fill_value=0), s.reindex(cats, fill_value=0))
            js_dists.append(jsd)
        if js_dists:
            scores['JS_Distance_Mean'] = float(np.mean(js_dists))
            scores['JS_Similarity'] = 1 - scores['JS_Distance_Mean']
        return scores
    
    def correlation_preservation_score(self):
        """Calculate correlation structure preservation."""
        if len(self.numerical_features) < 2:
            return 0
        
        real_corr = self.real_df[self.numerical_features].corr()
        synt_corr = self.synt_df[self.numerical_features].corr()
        
        # Calculate mean absolute difference in correlations
        corr_diff = np.abs(real_corr - synt_corr)
        upper_triangle = np.triu_indices_from(corr_diff, k=1)
        mean_diff = corr_diff.values[upper_triangle].mean()
        
        return 1 - mean_diff
    
    def privacy_score(self):
        """Calculate basic privacy score using nearest neighbor distance."""
        # Encode all features for distance calculation
        real_encoded = self.real_df.copy()
        synt_encoded = self.synt_df.copy()
        
        for col in self.categorical_features:
            le = LabelEncoder()
            combined = pd.concat([self.real_df[col], self.synt_df[col]])
            le.fit(combined)
            real_encoded[col] = le.transform(self.real_df[col])
            synt_encoded[col] = le.transform(self.synt_df[col])
        
        # Normalize features
        scaler = StandardScaler()
        real_scaled = scaler.fit_transform(real_encoded)
        synt_scaled = scaler.transform(synt_encoded)
        
        # Calculate minimum distances (sample for efficiency)
        sample_size = min(1000, len(synt_scaled))
        indices = np.random.choice(len(synt_scaled), sample_size, replace=False)
        
        min_distances = []
        for i in indices:
            distances = np.linalg.norm(synt_scaled[i] - real_scaled, axis=1)
            min_distances.append(np.min(distances))
        
        privacy_score = np.mean([d > 0.1 for d in min_distances])  # Threshold for privacy
        return privacy_score
    
    def comprehensive_evaluation(self, target_col=None, include_privacy=True, use_similarity=True):
        """Run comprehensive evaluation and return all scores.
        
        Args:
            target_col (str|None): Target column for utility (TSTR) evaluation.
            include_privacy (bool): Whether to include privacy in overall score.
            use_similarity (bool): If True use similarity variants, else use raw distances inverted.
        """
        print(f"Running comprehensive evaluation for {self.model_name}")
        print("=" * 60)
        
        stats_scores = self.statistical_similarity_scores()
        corr_score = self.correlation_preservation_score()
        utility_results = self.utility_score(target_col=target_col)
        privacy_score = self.privacy_score() if include_privacy else None
        
        results = {
            'Model': self.model_name,
            'Dataset_Size_Real': len(self.real_df),
            'Dataset_Size_Synthetic': len(self.synt_df),
            'Numerical_Features': len(self.numerical_features),
            'Categorical_Features': len(self.categorical_features)
        }
        results.update(stats_scores)
        results['Correlation_Score'] = corr_score
        if privacy_score is not None:
            results['Privacy_Score'] = privacy_score
        if utility_results:
            results.update(utility_results)
        
        # Select normalized components for overall quality
        if use_similarity:
            ks_val = stats_scores.get('KS_Similarity')
            w_val = stats_scores.get('Wasserstein_Similarity')
            js_val = stats_scores.get('JS_Similarity')
        else:
            # Invert means to similarities if only raw distances exist
            ks_val = 1 - stats_scores.get('KS_Mean', 0) if 'KS_Mean' in stats_scores else None
            w_mean = stats_scores.get('Wasserstein_Mean')
            w_val = 1 - (w_mean / (1 + w_mean)) if w_mean is not None else None
            js_val = 1 - stats_scores.get('JS_Distance_Mean', 0) if 'JS_Distance_Mean' in stats_scores else None
        
        util_val = None
        if utility_results:
            # Prefer accuracy ratio if present
            util_val = utility_results.get('Utility_Ratio_Acc') or utility_results.get('Utility_Ratio') 
        
        components = [v for v in [ks_val, w_val, js_val, corr_score, util_val, (privacy_score if include_privacy else None)] if v is not None]
        results['Overall_Quality'] = float(np.mean(components)) if components else 0.0
        
        print("\nEVALUATION RESULTS:")
        print("-" * 40)
        for key, value in results.items():
            if isinstance(value, float):
                print(f"{key}: {value:.4f}")
            else:
                print(f"{key}: {value}")
        return results
    
    def create_evaluation_plots(self, save_dir="plots"):
        """Create all evaluation plots for the paper."""
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        # 1. Distribution Comparison Plot
        self._plot_distributions(save_dir)
        
        # 2. Correlation Heatmaps
        if len(self.numerical_features) > 1:
            self._plot_correlations(save_dir)
        
        # 3. Statistical Metrics Summary
        self._plot_metrics_summary(save_dir)
        
        # 4. PCA Visualization
        if len(self.numerical_features) > 1:
            self._plot_pca(save_dir)
        
        # 5. Feature Importance Comparison
        if self.categorical_features:
            self._plot_feature_importance(save_dir)
        
        print(f"All plots saved to {save_dir}/ directory")
    
    def _plot_distributions(self, save_dir):
        """Plot feature distributions comparison."""
        # Numerical features
        if self.numerical_features:
            n_num = len(self.numerical_features)
            fig, axes = plt.subplots((n_num + 2) // 3, 3, figsize=(15, 5 * ((n_num + 2) // 3)))
            axes = axes.flatten() if n_num > 1 else [axes]
            
            for i, col in enumerate(self.numerical_features):
                ax = axes[i] if n_num > 1 else axes
                ax.hist(self.real_df[col], alpha=0.6, label='Real', bins=30, density=True)
                ax.hist(self.synt_df[col], alpha=0.6, label='Synthetic', bins=30, density=True)
                ax.set_title(f'{col} Distribution')
                ax.set_xlabel(col)
                ax.set_ylabel('Density')
                ax.legend()
                ax.grid(True, alpha=0.3)
            
            # Remove empty subplots
            for j in range(i + 1, len(axes)):
                fig.delaxes(axes[j])
            
            plt.tight_layout()
            plt.savefig(f"{save_dir}/{self.model_name}_numerical_distributions.pdf")
            plt.show()
        
        # Categorical features
        if self.categorical_features:
            n_cat = len(self.categorical_features)
            fig, axes = plt.subplots((n_cat + 2) // 3, 3, figsize=(15, 5 * ((n_cat + 2) // 3)))
            axes = axes.flatten() if n_cat > 1 else [axes]
            
            for i, col in enumerate(self.categorical_features):
                ax = axes[i] if n_cat > 1 else axes
                
                real_counts = self.real_df[col].value_counts()
                synt_counts = self.synt_df[col].value_counts()
                
                all_cats = real_counts.index.union(synt_counts.index)
                real_probs = real_counts.reindex(all_cats, fill_value=0) / len(self.real_df)
                synt_probs = synt_counts.reindex(all_cats, fill_value=0) / len(self.synt_df)
                
                x = np.arange(len(all_cats))
                width = 0.35
                
                ax.bar(x - width/2, real_probs, width, label='Real', alpha=0.7)
                ax.bar(x + width/2, synt_probs, width, label='Synthetic', alpha=0.7)
                ax.set_title(f'{col} Distribution')
                ax.set_xlabel(col)
                ax.set_ylabel('Probability')
                ax.set_xticks(x)
                ax.set_xticklabels(all_cats, rotation=45)
                ax.legend()
                ax.grid(True, alpha=0.3)
            
            # Remove empty subplots
            for j in range(i + 1, len(axes)):
                fig.delaxes(axes[j])
            
            plt.tight_layout()
            plt.savefig(f"{save_dir}/{self.model_name}_categorical_distributions.pdf")
            plt.show()
    
    def _plot_correlations(self, save_dir):
        """Plot correlation comparison."""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        real_corr = self.real_df[self.numerical_features].corr()
        synt_corr = self.synt_df[self.numerical_features].corr()
        diff_corr = np.abs(real_corr - synt_corr)
        
        # Real correlations
        sns.heatmap(real_corr, annot=True, cmap='coolwarm', center=0, 
                   square=True, ax=axes[0], cbar_kws={'shrink': 0.8})
        axes[0].set_title('Real Data Correlations')
        
        # Synthetic correlations
        sns.heatmap(synt_corr, annot=True, cmap='coolwarm', center=0, 
                   square=True, ax=axes[1], cbar_kws={'shrink': 0.8})
        axes[1].set_title(f'{self.model_name} Correlations')
        
        # Differences
        sns.heatmap(diff_corr, annot=True, cmap='Reds', 
                   square=True, ax=axes[2], cbar_kws={'shrink': 0.8})
        axes[2].set_title('Absolute Differences')
        
        plt.tight_layout()
        plt.savefig(f"{save_dir}/{self.model_name}_correlations.pdf")
        plt.show()
    
    def _plot_metrics_summary(self, save_dir):
        """Plot summary of evaluation metrics."""
        stats_scores = self.statistical_similarity_scores()
        corr_score = self.correlation_preservation_score()
        utility_results = self.utility_score()
        privacy_score = self.privacy_score()
        
        metrics = {
            'KS Score': stats_scores.get('KS_Score', 0),
            'Wasserstein': stats_scores.get('Wasserstein_Score', 0),
            'Jensen-Shannon': stats_scores.get('JS_Score', 0),
            'Correlation': corr_score,
            'ML Utility': utility_results['Utility_Ratio'] if utility_results else 0,
            'Privacy': privacy_score
        }
        
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(metrics.keys(), metrics.values(), 
                     color=['skyblue', 'lightgreen', 'orange', 'pink', 'lightcoral', 'gold'])
        
        ax.set_ylabel('Score')
        ax.set_title(f'{self.model_name} - Evaluation Metrics Summary')
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, value in zip(bars, metrics.values()):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{value:.3f}', ha='center', va='bottom')
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(f"{save_dir}/{self.model_name}_metrics_summary.pdf")
        plt.show()
    
    def _plot_pca(self, save_dir):
        """Plot PCA comparison."""
        # Prepare data
        real_data = self.real_df[self.numerical_features].fillna(0)
        synt_data = self.synt_df[self.numerical_features].fillna(0)
        
        # Standardize
        scaler = StandardScaler()
        real_scaled = scaler.fit_transform(real_data)
        synt_scaled = scaler.transform(synt_data)
        
        # PCA
        pca = PCA(n_components=2)
        real_pca = pca.fit_transform(real_scaled)
        synt_pca = pca.transform(synt_scaled)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.scatter(real_pca[:, 0], real_pca[:, 1], alpha=0.6, label='Real', s=20)
        ax.scatter(synt_pca[:, 0], synt_pca[:, 1], alpha=0.6, label=self.model_name, s=20)
        ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
        ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
        ax.set_title(f'{self.model_name} - PCA Comparison')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"{save_dir}/{self.model_name}_pca_comparison.pdf")
        plt.show()
    
    def _plot_feature_importance(self, save_dir):
        """Plot feature importance comparison."""
        if not self.categorical_features:
            return
        
        target_col = self.categorical_features[-1]
        feature_cols = [col for col in self.real_df.columns if col != target_col]
        
        # Encode data
        real_encoded = self.real_df.copy()
        synt_encoded = self.synt_df.copy()
        
        for col in self.categorical_features:
            if col != target_col:
                le = LabelEncoder()
                combined = pd.concat([self.real_df[col], self.synt_df[col]])
                le.fit(combined)
                real_encoded[col] = le.transform(self.real_df[col])
                synt_encoded[col] = le.transform(self.synt_df[col])
        
        # Encode target
        target_le = LabelEncoder()
        real_encoded[target_col] = target_le.fit_transform(self.real_df[target_col])
        synt_encoded[target_col] = target_le.transform(self.synt_df[target_col])
        
        # Train models
        rf_real = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_synt = RandomForestClassifier(n_estimators=100, random_state=42)
        
        rf_real.fit(real_encoded[feature_cols], real_encoded[target_col])
        rf_synt.fit(synt_encoded[feature_cols], synt_encoded[target_col])
        
        # Get importances
        real_importance = pd.Series(rf_real.feature_importances_, index=feature_cols)
        synt_importance = pd.Series(rf_synt.feature_importances_, index=feature_cols)
        
        # Plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        real_importance.sort_values(ascending=True).plot(kind='barh', ax=ax1, color='skyblue')
        ax1.set_title('Feature Importance - Real Data')
        ax1.set_xlabel('Importance')
        
        synt_importance.sort_values(ascending=True).plot(kind='barh', ax=ax2, color='orange')
        ax2.set_title(f'Feature Importance - {self.model_name}')
        ax2.set_xlabel('Importance')
        
        plt.tight_layout()
        plt.savefig(f"{save_dir}/{self.model_name}_feature_importance.pdf")
        plt.show()

# Usage function for easy calling
def evaluate_model(real_file, synthetic_file, model_name="CTGAN", create_plots=True, ignore_cols=None, target_col=None, use_similarity=True, include_privacy=True):
    evaluator = PaperEvaluationSuite(real_file, synthetic_file, model_name, ignore_cols=ignore_cols)
    results = evaluator.comprehensive_evaluation(target_col=target_col, use_similarity=use_similarity, include_privacy=include_privacy)
    if create_plots:
        evaluator.create_evaluation_plots()
    return results

# Example usage:
if __name__ == "__main__":
    results_ctgan = evaluate_model(
        real_file="dataset/churn.csv",
        synthetic_file="results/synthetic_churn.csv",
        model_name="CTGAN",
        ignore_cols=["customerID"]
    )

    results_ctgan = evaluate_model(
        real_file="dataset/census.csv",
        synthetic_file="results/synthetic_census.csv",
        model_name="CTGAN"
    )

    results_ctgan_tm = evaluate_model(
        real_file="dataset/census.csv",
        synthetic_file="results/tm_synthetic_census.csv",
        model_name="CTGAN-TM"
    )