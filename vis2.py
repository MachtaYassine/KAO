"""
Road Safety Analysis System - Refactored
Analyzes accident data to identify high-risk road segments
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import KernelDensity
from pathlib import Path
from datetime import datetime
from typing import List, Tuple, Dict, Optional


# ===============================
# Constants & Configuration
# ===============================

class Colors:
    """Color scheme for visualizations"""
    SEGMENTS = '#E63946'
    PDI_BASE = '#457B9D'
    PDI_EXTENDED = '#2A9D8F'
    PDI_CREATED = '#F4A261'
    INJURIES = '#FF4444'
    DEATHS = '#000000'


class Config:
    """Configuration for road analysis"""
    
    def __init__(
        self,
        json_path: str,
        road_pattern: str,
        governorate: str,
        road_name: str = "RN7",
        start_year: int = 2015,
        end_year: int = 2025,
        bin_size_m: int = 1000,
        kde_bandwidth: int = 1500,
        handpicked_pois: Optional[List[Tuple[float, float]]] = None,
        output_dir: str = "resultats"
    ):
        self.json_path = json_path
        self.road_pattern = road_pattern
        self.governorate = governorate
        self.road_name = road_name
        self.start_year = start_year
        self.end_year = end_year
        self.bin_size_m = bin_size_m
        self.kde_bandwidth = kde_bandwidth
        self.handpicked_pois = handpicked_pois or []
        self.output_dir = Path(output_dir)
        self._setup_output_dir()
    
    def _setup_output_dir(self):
        """Create timestamped output directory"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = self.output_dir / f"{self.road_name}_{self.governorate}_debut_{self.start_year}_{timestamp}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        
        with open(self.run_dir / "config.txt", "w", encoding="utf-8") as f:
            f.write(f"Route: {self.road_name}\n")
            f.write(f"Governorate: {self.governorate}\n")
            f.write(f"Period: {self.start_year}-{self.end_year}\n")
            f.write(f"Segment size: {self.bin_size_m}m\n")
            f.write(f"KDE bandwidth: {self.kde_bandwidth}m\n")
            f.write(f"Predefined POIs: {len(self.handpicked_pois)}\n")


# ===============================
# Data Processing
# ===============================

class DataLoader:
    """Handles data loading and preprocessing"""
    
    @staticmethod
    def load_and_filter(config: Config) -> pd.DataFrame:
        """Load and filter accident data"""
        with open(config.json_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        
        df = pd.DataFrame(raw["accidents"])
        # print(len(df))
        # print(config.road_pattern)
        df = df[df["Lieu"].str.contains(config.road_pattern, case=False, na=False, regex=True)]
        # print(len(df))
        df = df[df["Gouvernorat"].str.contains(config.governorate, case=False, na=False)]
        # print(len(df))
        # Parse position and temporal data
        df["position_m"] = pd.to_numeric(df["klm"], errors="coerce") * 1000
        df = df.dropna(subset=["position_m"])
        df["date"] = pd.to_datetime(df["Date complete"], errors="coerce")
        df["année"] = df["date"].dt.year
        df = df[(df["année"] >= config.start_year) & (df["année"] <= config.end_year)]
        df["mois"] = df["date"].dt.month
        df["heure"] = pd.to_numeric(df["Heure"], errors="coerce")
        
        # Parse casualties
        df["blesses"] = pd.to_numeric(df["Blesses"], errors="coerce").fillna(0)
        df["tues"] = pd.to_numeric(df["Tues"], errors="coerce").fillna(0)
        
        # Kilometer markers
        df["km_floor"] = np.floor(df["position_m"] / 1000).astype(int)
        df["km_ceil"] = np.ceil(df["position_m"] / 1000).astype(int)
        
        return df


class SegmentDetector:
    """Detects high-risk road segments"""
    
    @staticmethod
    def detect_segments(df: pd.DataFrame, bin_size_m: int = 1000, min_accidents: int = 1) -> pd.DataFrame:
        """Identify high-accident segments"""
        df["km_segment"] = (df["position_m"] // bin_size_m) * bin_size_m
        
        segment_stats = df.groupby("km_segment").agg({
            "Num accident": "count",
            "blesses": "sum",
            "tues": "sum"
        }).rename(columns={"Num accident": "accidents"}).sort_values("accidents", ascending=False)
        
        segments_df = segment_stats.reset_index()
        segments_df = segments_df[segments_df["accidents"] >= min_accidents]
        segments_df["start_km"] = segments_df["km_segment"] / 1000
        segments_df["end_km"] = segments_df["start_km"] + bin_size_m / 1000
        
        return segments_df
    
    @staticmethod
    def filter_by_pois(segments_df: pd.DataFrame, pois: List[Tuple[float, float]]) -> pd.DataFrame:
        """Remove segments that overlap with predefined POIs"""
        poi_segments = set()
        for start_m, end_m in pois:
            poi_segments.update(range(int(np.floor(start_m/1000)), int(np.ceil(end_m/1000))+1))
        
        segments_df["segment_range"] = segments_df.apply(
            lambda row: list(range(int(row["start_km"]), int(row["end_km"]))), axis=1
        )
        segments_df["overlaps_poi"] = segments_df["segment_range"].apply(
            lambda seg_range: any(km in poi_segments for km in seg_range)
        )
        
        return segments_df[~segments_df["overlaps_poi"]]


class POIAnalyzer:
    """Analyzes Points of Interest (dangerous segments)"""
    
    @staticmethod
    def analyze_pois(df: pd.DataFrame, pois: List[Tuple[float, float]]) -> pd.DataFrame:
        """Calculate statistics for each POI"""
        poi_stats = []
        
        for start_m, end_m in pois:
            start_km = int(np.floor(start_m / 1000))
            end_km = int(np.ceil(end_m / 1000))
            
            subset = df[
                ((df["km_floor"] >= start_km) & (df["km_floor"] <= end_km)) |
                ((df["km_ceil"] >= start_km) & (df["km_ceil"] <= end_km))
            ]
            
            label = f"{start_km}-{end_km}" if start_km != end_km else f"{start_km}"
            
            poi_stats.append({
                "poi_label": label,
                "accidents": len(subset),
                "blesses": int(subset["blesses"].sum()),
                "tues": int(subset["tues"].sum())
            })
        
        return pd.DataFrame(poi_stats)
    
    @staticmethod
    def unify_data(segments_df: pd.DataFrame, pois: List[Tuple[float, float]], df: pd.DataFrame) -> pd.DataFrame:
        """Combine segments and POIs into unified format"""
        segments = []
        for _, row in segments_df.iterrows():
            segments.append({
                'km': int(row["start_km"]),
                'km_end': None,
                'label': f"{int(row['start_km'])}",
                'accidents': row["accidents"],
                'blesses': row["blesses"],
                'tues': row["tues"],
                'source': 'Segments',
                'is_range': False
            })
        
        pois_unified = []
        for start_m, end_m in pois:
            start_km = int(np.floor(start_m / 1000))
            end_km = int(np.ceil(end_m / 1000))
            
            subset = df[
                ((df["km_floor"] >= start_km) & (df["km_floor"] <= end_km)) |
                ((df["km_ceil"] >= start_km) & (df["km_ceil"] <= end_km))
            ]
            
            label = f"{start_km}-{end_km}" if start_km != end_km else f"{start_km}"
            
            pois_unified.append({
                'km': start_km,
                'km_end': end_km,
                'label': label,
                'accidents': len(subset),
                'blesses': int(subset["blesses"].sum()),
                'tues': int(subset["tues"].sum()),
                'source': 'POI',
                'is_range': start_km != end_km
            })
        
        return pd.DataFrame(segments + pois_unified)
    
    @staticmethod
    def extend_pois(df: pd.DataFrame) -> pd.DataFrame:
        """Extend POIs by merging with adjacent segments"""
        df_extended = df.copy()
        extended_indices = []
        
        for i, poi_row in df_extended[df_extended['is_range']].iterrows():
            adjacent = [
                (j, seg_row['km'], seg_row['accidents'], seg_row['blesses'], seg_row['tues'])
                for j, seg_row in df_extended[~df_extended['is_range']].iterrows()
                if j not in extended_indices and seg_row['km'] in [poi_row['km']-1, poi_row['km_end']+1]
            ]
            
            if adjacent:
                new_start = poi_row['km']
                new_end = poi_row['km_end']
                new_accidents = poi_row['accidents']
                new_blesses = poi_row['blesses']
                new_tues = poi_row['tues']
                
                for seg_idx, seg_km, seg_acc, seg_bles, seg_tue in adjacent:
                    new_start = min(new_start, seg_km)
                    new_end = max(new_end, seg_km)
                    new_accidents += seg_acc
                    new_blesses += seg_bles
                    new_tues += seg_tue
                    extended_indices.append(seg_idx)
                
                df_extended.at[i, 'km'] = new_start
                df_extended.at[i, 'km_end'] = new_end
                df_extended.at[i, 'label'] = f"{new_start}-{new_end}" if new_start != new_end else f"{new_start}"
                df_extended.at[i, 'accidents'] = new_accidents
                df_extended.at[i, 'blesses'] = new_blesses
                df_extended.at[i, 'tues'] = new_tues
                df_extended.at[i, 'source'] = 'POI Extended'
        
        return df_extended.drop(extended_indices).reset_index(drop=True)
    
    @staticmethod
    def create_pois_from_consecutive(df: pd.DataFrame) -> pd.DataFrame:
        """Create POIs from consecutive segments"""
        segments = df[~df['is_range']].sort_values('km')
        new_pois = []
        used_indices = []
        
        i = 0
        while i < len(segments):
            group = [segments.iloc[i]]
            idx = [segments.index[i]]
            j = i + 1
            
            while j < len(segments) and segments.iloc[j]['km'] == group[-1]['km'] + 1:
                group.append(segments.iloc[j])
                idx.append(segments.index[j])
                j += 1
            
            if len(group) >= 2:
                new_pois.append({
                    'km': group[0]['km'],
                    'km_end': group[-1]['km'],
                    'label': f"{group[0]['km']}-{group[-1]['km']}",
                    'accidents': sum(s['accidents'] for s in group),
                    'blesses': sum(s['blesses'] for s in group),
                    'tues': sum(s['tues'] for s in group),
                    'source': 'POI Created',
                    'is_range': True
                })
                used_indices.extend(idx)
            
            i = j if j > i + 1 else i + 1
        
        df = df.drop(used_indices)
        return pd.concat([df, pd.DataFrame(new_pois)], ignore_index=True) if new_pois else df


# ===============================
# Visualization
# ===============================

class Visualizer:
    """Handles all visualization tasks"""
    
    def __init__(self, config: Config):
        self.config = config
        self._setup_style()
    
    def _setup_style(self):
        """Configure matplotlib style"""
        sns.set_theme(style="whitegrid", context="talk")
        plt.rcParams['font.family'] = 'DejaVu Sans'
        plt.rcParams['figure.facecolor'] = 'white'
    
    def _save_figure(self, filename: str):
        """Save figure with consistent settings"""
        plt.tight_layout()
        plt.savefig(self.config.run_dir / filename, dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_kde_density(self, df: pd.DataFrame):
        """Densité spatiale des accidents (Kernel Density Estimation)"""
        X = df[["position_m"]].values
        kde = KernelDensity(kernel="gaussian", bandwidth=self.config.kde_bandwidth)
        kde.fit(X)
        
        x_grid = np.linspace(X.min(), X.max(), 2000).reshape(-1, 1)
        densité = np.exp(kde.score_samples(x_grid))
        
        fig, ax = plt.subplots(figsize=(14, 6))
        ax.plot(x_grid / 1000, densité, linewidth=2, color=Colors.PDI_BASE)
        ax.set_xlabel("Point kilométrique (pk)", fontweight='bold')
        ax.set_ylabel("Densité d'accidents (unité arbitraire)", fontweight='bold')
        ax.set_title(
            f"Estimation de densité par noyau (KDE) — {self.config.road_name}, {self.config.governorate}\n"
            f"Période {self.config.start_year}–{self.config.end_year}",
            fontweight='bold'
        )
        ax.grid(True, alpha=0.3, linestyle='--')
        
        self._save_figure("01_densite_kde.png")
    
    def plot_histogram(self, df: pd.DataFrame):
        """Distribution spatiale des accidents"""
        fig, ax = plt.subplots(figsize=(14, 6))
        ax.hist(df["position_m"] / 1000, bins=50, color=Colors.SEGMENTS, alpha=0.7, edgecolor='black')
        ax.set_xlabel("Point kilométrique (pk)", fontweight='bold')
        ax.set_ylabel("Nombre d'accidents", fontweight='bold')
        ax.set_title(
            f"Distribution spatiale des accidents — {self.config.road_name}, {self.config.governorate}\n"
            f"Période {self.config.start_year}–{self.config.end_year}",
            fontweight='bold'
        )
        ax.grid(True, alpha=0.3, axis='y', linestyle='--')
        
        self._save_figure("02_distribution_spatiale.png")
    
    def plot_poi_statistics(self, poi_df: pd.DataFrame):
        """Accidents, blessés et décès par sections kilométriques du projet"""
        fig, ax1 = plt.subplots(figsize=(14, 6))
        
        x_pos = range(len(poi_df))
        ax1.bar(x_pos, poi_df["accidents"], color=Colors.PDI_BASE, edgecolor='black', alpha=0.7, label='Accidents')
        ax1.set_xlabel("Sections du projet (pk)", fontweight='bold')
        ax1.set_ylabel("Nombre d'accidents", fontweight='bold')
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(poi_df["poi_label"], rotation=45, ha='right')
        
        ax2 = ax1.twinx()
        ax2.plot(x_pos, poi_df["blesses"], color=Colors.INJURIES, marker='o', linewidth=2, label='Blessés')
        ax2.plot(x_pos, poi_df["tues"], color=Colors.DEATHS, marker='x', linewidth=2, label='Décès')
        ax2.set_ylabel("Nombre de blessés/décès", fontweight='bold')
        
        ax1.set_title(
            f"Accidentalité, blessures et mortalité par sections kilométriques du projet\n"
            f"{self.config.road_name}, {self.config.governorate} — Période {self.config.start_year}–{self.config.end_year}",
            fontweight='bold'
        )
        
        # Combine legends with smaller font
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='best', frameon=True, fontsize=8)
        
        ax1.grid(True, alpha=0.3, axis='y', linestyle='--')
        ax2.grid(False)
        
        self._save_figure("03_accidents_blessures_mortalite_par_pdi.png")
    
    def plot_combined_analysis(self, combined_df: pd.DataFrame, min_accidents: int, extended: bool = False):
        """Vue consolidée des segments et Sections du projet"""
        df_sorted = combined_df.sort_values('km').reset_index(drop=True)
        
        color_map = {
            'Segments': Colors.SEGMENTS,
            'POI': Colors.PDI_BASE,
            'POI Extended': Colors.PDI_EXTENDED,
            'POI Created': Colors.PDI_CREATED
        }
        colors = df_sorted['source'].map(color_map)
        
        fig, ax1 = plt.subplots(figsize=(14, 6))
        
        x_pos = range(len(df_sorted))
        ax1.bar(x_pos, df_sorted['accidents'], color=colors, alpha=0.85, edgecolor='black', linewidth=0.8)
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(df_sorted['label'], rotation=45, ha='right',fontsize=10)
        ax1.set_xlabel("Localisation (pk)", fontweight='bold')
        ax1.set_ylabel("Nombre d'accidents", fontweight='bold')
        
        ax2 = ax1.twinx()
        ax2.plot(x_pos, df_sorted['blesses'], color=Colors.INJURIES, marker='o', linewidth=2, label='Blessés')
        ax2.plot(x_pos, df_sorted['tues'], color=Colors.DEATHS, marker='x', linewidth=2, label='Décès')
        ax2.set_ylabel("Nombre de blessés/décès", fontweight='bold')
        
        if extended:
            title_prefix = "Zones accidentogènes — Analyse approfondie"
        else:
            title_prefix = "Zones accidentogènes identifiées"
        
        ax1.set_title(
            f"{title_prefix} (seuil ≥ {min_accidents} accident{'s' if min_accidents > 1 else ''})\n"
            f"{self.config.road_name}, {self.config.governorate} — Période {self.config.start_year}–{self.config.end_year}",
            fontweight='bold'
        )
        
        # Create legend
        from matplotlib.patches import Patch
        if extended:
            legend_elements = [
                Patch(facecolor=Colors.SEGMENTS, alpha=0.85, edgecolor='black', label='PKs détectés isolés (ONSR)'),
                Patch(facecolor=Colors.PDI_BASE, alpha=0.85, edgecolor='black', label='Sections du projet'),
                Patch(facecolor=Colors.PDI_EXTENDED, alpha=0.85, edgecolor='black', label='Sections du projet étendus avec PKs voisins (ONSR)'),
                Patch(facecolor=Colors.PDI_CREATED, alpha=0.85, edgecolor='black', label='Sections créées suite à agglomération de PKs détectés')
            ]
        else:
            legend_elements = [
                Patch(facecolor=Colors.SEGMENTS, alpha=0.85, edgecolor='black', label='PKs détectés (ONSR)'),
                Patch(facecolor=Colors.PDI_BASE, alpha=0.85, edgecolor='black', label='Sections du projet')
            ]
        
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(
            handles=legend_elements + lines2,
            labels=[e.get_label() for e in legend_elements] + labels2,
            loc='best',
            frameon=True,
            fontsize=8
        )
        
        ax1.grid(True, alpha=0.3, axis='y', linestyle='--')
        ax2.grid(False)
        
        if extended:
            prefix = "zones_accidentogenes_etendues"
        else:
            prefix = "zones_accidentogenes"
        
        filename = f"05_seuil{min_accidents}_{prefix}_barres_lignes.png"
        self._save_figure(filename)
    
    def plot_yearly_trends(self, df: pd.DataFrame, pois: List[Tuple[float, float]]):
        """Tendances annuelles par Sections du projet"""
        for idx, (start_m, end_m) in enumerate(pois, 1):
            start_km = int(np.floor(start_m / 1000))
            end_km = int(np.ceil(end_m / 1000))
            
            subset = df[
                ((df["km_floor"] >= start_km) & (df["km_floor"] <= end_km)) |
                ((df["km_ceil"] >= start_km) & (df["km_ceil"] <= end_km))
            ]
            
            yearly_counts = subset.groupby("année").size()
            all_years = pd.Series(range(self.config.start_year, self.config.end_year + 1))
            yearly_counts = yearly_counts.reindex(all_years, fill_value=0)
            
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(yearly_counts.index, yearly_counts.values, marker='o', linewidth=2.5,
                   markersize=9, color='#1D3557', markerfacecolor=Colors.PDI_BASE, 
                   markeredgewidth=2, markeredgecolor='#1D3557')
            
            label = f"{start_km}–{end_km}" if start_km != end_km else f"{start_km}"
            ax.set_title(
                f"Évolution temporelle de l'accidentalité — Sections du projet {label} (pk)\n"
                f"{self.config.road_name}, {self.config.governorate}",
                fontweight='bold', pad=15
            )
            ax.set_xlabel("Année", fontweight='bold')
            ax.set_ylabel("Nombre d'accidents", fontweight='bold')
            ax.set_xticks(range(self.config.start_year, self.config.end_year + 1))
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
            ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
            ax.grid(True, alpha=0.3, linestyle='--')
            
            self._save_figure(f"06_{idx:02d}_tendance_pdi_{start_km}_{end_km}km.png")
    
    def plot_causes_heatmap(self, df: pd.DataFrame, pois: List[Tuple[float, float]]):
        """Matrice de causalité par Sections du projet"""
        if 'causes' not in df.columns or df['causes'].isna().all():
            print("  Avertissement: Données insuffisantes pour l'analyse des causes")
            return
        
        def get_poi_label(position):
            for start, end in pois:
                start_km = int(np.floor(start / 1000))
                end_km = int(np.ceil(end / 1000))
                if start_km * 1000 <= position <= end_km * 1000:
                    return f"{start_km}–{end_km}" if start_km != end_km else f"{start_km}"
            return None
        
        df['Sections du projet'] = df['position_m'].apply(get_poi_label)
        df_poi = df[df['Sections du projet'].notna()].copy()
        
        if len(df_poi) == 0:
            print("  Avertissement: Aucun accident dans les Sections du projet pour l'analyse des causes")
            return
        
        pivot = df_poi.pivot_table(
            index="Sections du projet",
            columns="causes",
            values="Num accident",
            aggfunc="count",
            fill_value=0
        )
        
        pivot["sort_key"] = pivot.index.to_series().str.extract(r"^(\d+)")[0].astype(int)
        pivot = pivot.sort_values("sort_key").drop(columns="sort_key")
        
        fig, ax = plt.subplots(figsize=(16, max(12, len(pivot))))
        sns.heatmap(
            pivot,
            cmap="RdYlBu_r",
            annot=True,
            fmt='d',
            cbar_kws={'label': "Nombre d'accidents"},
            linewidths=0.5,
            linecolor='gray',
            ax=ax
        )
        
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
        ax.set_title(
            f"Causes des accidents par sections kilométriques du projet\n"
            f"{self.config.road_name}, {self.config.governorate} — Période {self.config.start_year}–{self.config.end_year}",
            fontweight='bold', pad=20
        )
        ax.set_xlabel("Facteur causal", fontweight='bold')
        ax.set_ylabel("Sections du projet (pk)", fontweight='bold')
        
        self._save_figure("07_matrice_causalite_pdi.png")
    
    def plot_accident_types_analysis(self, df: pd.DataFrame):
        """Analyse des types d'accidents et participants"""
        if 'Type accident' not in df.columns or df['Type accident'].isna().all():
            print("  Avertissement: Données insuffisantes pour l'analyse des types d'accidents")
            return
        
        from collections import Counter
        
        df_clean = df[df['Type accident'].notna()].copy()
        
        # Extract participants
        participants = []
        for accident_type in df_clean['Type accident']:
            parts = accident_type.replace('-', ' ').split()
            participants.extend([p.strip().lower() for p in parts if len(p.strip()) > 2])
        
        participant_counts = Counter(participants)
        
        # Create two-panel figure
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
        
        # Left: Top accident types
        type_counts = df_clean['Type accident'].value_counts().head(15)
        
        bars1 = ax1.barh(range(len(type_counts)), type_counts.values, 
                        color=Colors.SEGMENTS, alpha=0.8, edgecolor='black', linewidth=0.8)
        ax1.set_yticks(range(len(type_counts)))
        ax1.set_yticklabels(type_counts.index, fontsize=9)
        ax1.set_xlabel("Nombre d'accidents", fontweight='bold')
        ax1.set_title("Types d'accidents les plus fréquents", fontweight='bold', pad=10)
        ax1.grid(True, alpha=0.3, axis='x', linestyle='--')
        ax1.invert_yaxis()
        
        for i, val in enumerate(type_counts.values):
            ax1.text(val + 0.3, i, f'{int(val)}', va='center', fontsize=8, fontweight='bold')
        
        # Right: Participant frequency
        participant_mapping = {
            'moto': ('Motocyclette', Colors.SEGMENTS),
            'voiture': ('Voiture', Colors.PDI_BASE),
            'pieton': ('Piéton', Colors.PDI_EXTENDED),
            'piéton': ('Piéton', Colors.PDI_EXTENDED),
            'camion': ('Camion', Colors.PDI_CREATED),
            'camionnette': ('Camionnette', '#8B4513'),
            'bus': ('Bus', '#FF6B6B'),
            'taxi': ('Taxi', '#FFD93D'),
            'obstacle': ('Obstacle fixe', '#95A5A6'),
            'lourd': ('Poids lourd', '#34495E'),
            'poids': ('Poids lourd', '#34495E'),
        }
        
        top_participants = dict(participant_counts.most_common(12))
        cleaned_participants = {}
        colors_participants = []
        
        for key, count in top_participants.items():
            if key in participant_mapping:
                label, color = participant_mapping[key]
                if label not in cleaned_participants:
                    cleaned_participants[label] = count
                    colors_participants.append(color)
                else:
                    cleaned_participants[label] += count
        
        sorted_participants = dict(sorted(cleaned_participants.items(), 
                                         key=lambda x: x[1], reverse=True))
        
        bars2 = ax2.barh(range(len(sorted_participants)), list(sorted_participants.values()),
                        color=colors_participants[:len(sorted_participants)], alpha=0.8,
                        edgecolor='black', linewidth=0.8)
        ax2.set_yticks(range(len(sorted_participants)))
        ax2.set_yticklabels(list(sorted_participants.keys()), fontsize=9)
        ax2.set_xlabel("Fréquence d'implication", fontweight='bold')
        ax2.set_title("Participants les plus impliqués", fontweight='bold', pad=10)
        ax2.grid(True, alpha=0.3, axis='x', linestyle='--')
        ax2.invert_yaxis()
        
        for i, val in enumerate(sorted_participants.values()):
            ax2.text(val + 0.5, i, f'{int(val)}', va='center', fontsize=8, fontweight='bold')
        
        fig.suptitle(
            f"Analyse typologique des accidents — {self.config.road_name}, {self.config.governorate}\n"
            f"Période {self.config.start_year}–{self.config.end_year}",
            fontweight='bold', y=0.98
        )
        
        self._save_figure("08_analyse_types_accidents.png")
        
        # Temporal trends of accident types
        fig, ax = plt.subplots(figsize=(14, 7))
        top_5_types = df_clean['Type accident'].value_counts().head(5).index
        
        for acc_type in top_5_types:
            subset = df_clean[df_clean['Type accident'] == acc_type]
            yearly = subset.groupby('année').size()
            all_years = pd.Series(range(self.config.start_year, self.config.end_year + 1))
            yearly = yearly.reindex(all_years, fill_value=0)
            
            ax.plot(yearly.index, yearly.values, marker='o', linewidth=2.5,
                   markersize=7, label=acc_type[:30], alpha=0.8)
        
        ax.set_xlabel("Année", fontweight='bold')
        ax.set_ylabel("Nombre d'accidents", fontweight='bold')
        ax.set_title(
            f"Évolution temporelle des principaux types d'accidents\n"
            f"{self.config.road_name}, {self.config.governorate} — Période {self.config.start_year}–{self.config.end_year}",
            fontweight='bold', pad=20
        )
        ax.set_xticks(range(self.config.start_year, self.config.end_year + 1))
        ax.tick_params(axis='x', rotation=45)
        ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax.legend(loc='best', frameon=True, fontsize=8)
        ax.grid(True, alpha=0.3, linestyle='--')
        
        self._save_figure("09_tendance_types_accidents.png")
    
    def plot_poi_accident_types(self, df: pd.DataFrame, pois: List[Tuple[float, float]]):
        """Analyse des types d'accidents spécifiques aux Sections du projet"""
        if 'Type accident' not in df.columns or df['Type accident'].isna().all():
            print("  Avertissement: Données insuffisantes pour l'analyse des types d'accidents par PDI")
            return
        
        from collections import Counter
        
        def get_poi_info(position):
            for start, end in pois:
                start_km = int(np.floor(start / 1000))
                end_km = int(np.ceil(end / 1000))
                if start_km * 1000 <= position <= end_km * 1000:
                    label = f"{start_km}–{end_km}" if start_km != end_km else f"{start_km}"
                    return label, start_km
            return None, None
        
        df[['Sections du projet', 'section_km']] = df['position_m'].apply(get_poi_info).apply(pd.Series)
        df_poi = df[df['Sections du projet'].notna() & df['Type accident'].notna()].copy()
        
        if df_poi.empty:
            print("  Avertissement: Aucun accident dans les Sections du projet pour l'analyse des types")
            return
        
        # Figure 10: Type heatmap by POI
        pivot_types = df_poi.pivot_table(
            index=['section_km', 'Sections du projet'],
            columns='Type accident',
            values='Num accident',
            aggfunc='count',
            fill_value=0
        ).sort_index(level='section_km')
        
        top_types = df_poi['Type accident'].value_counts().head(10).index
        pivot_types = pivot_types[top_types]
        pivot_types.index = pivot_types.index.droplevel(0)
        
        fig, ax = plt.subplots(figsize=(16, max(12, len(pivot_types))))
        sns.heatmap(
            pivot_types,
            cmap="YlOrRd",
            annot=True,
            fmt='d',
            linewidths=0.5,
            linecolor='gray',
            cbar_kws={'label': "Nombre d'accidents"},
            ax=ax
        )
        
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
        ax.set_title(
            f"Types d'accidents par Sections du projet\n"
            f"{self.config.road_name}, {self.config.governorate} — Période {self.config.start_year}–{self.config.end_year}",
            fontweight='bold', pad=20
        )
        ax.set_xlabel("Type d'accident", fontweight='bold')
        ax.set_ylabel("Sections du projet (pk)", fontweight='bold')
        
        self._save_figure("10_matrice_types_par_pdi.png")
        
        # Figure 11: Participant involvement by POI
        pdi_participants = {}
        for pdi_label in df_poi['Sections du projet'].unique():
            pdi_subset = df_poi[df_poi['Sections du projet'] == pdi_label]
            participants = []
            
            for accident_type in pdi_subset['Type accident']:
                parts = accident_type.replace('-', ' ').split()
                participants.extend([p.strip().lower() for p in parts if len(p.strip()) > 2])
            
            pdi_participants[pdi_label] = Counter(participants)
        
        participant_mapping = {
            'moto': 'Moto',
            'voiture': 'Voiture',
            'pieton': 'Piéton',
            'piéton': 'Piéton',
            'camion': 'Camion',
            'camionnette': 'Camionnette',
            'bus': 'Bus',
            'taxi': 'Taxi',
            'lourd': 'Poids lourd',
            'poids': 'Poids lourd',
        }
        
        all_participants = set()
        for counts in pdi_participants.values():
            all_participants.update(counts.keys())
        
        clean_participants = {}
        for p in all_participants:
            if p in participant_mapping:
                clean_name = participant_mapping[p]
                if clean_name not in clean_participants:
                    clean_participants[clean_name] = p
        
        sorted_pdis = sorted(pdi_participants.keys(), key=lambda x: float(x.split('–')[0]))
        
        data_matrix = []
        for clean_name, orig_name in clean_participants.items():
            row = [pdi_participants[pdi].get(orig_name, 0) for pdi in sorted_pdis]
            data_matrix.append(row)
        
        fig, ax = plt.subplots(figsize=(14, 7))
        
        colors_stack = [Colors.SEGMENTS, Colors.PDI_BASE, Colors.PDI_EXTENDED,
                       Colors.PDI_CREATED, '#8B4513', '#FF6B6B', '#FFD93D', '#95A5A6']
        
        x_pos = np.arange(len(sorted_pdis))
        bottom = np.zeros(len(sorted_pdis))
        
        for idx, (clean_name, row) in enumerate(zip(clean_participants.keys(), data_matrix)):
            color = colors_stack[idx % len(colors_stack)]
            ax.bar(x_pos, row, bottom=bottom, label=clean_name,
                  color=color, alpha=0.85, edgecolor='black', linewidth=0.5)
            bottom += np.array(row)
        
        ax.set_xticks(x_pos)
        ax.set_xticklabels(sorted_pdis, rotation=45, ha='right')
        ax.set_xlabel("Sections du projet (pk)", fontweight='bold')
        ax.set_ylabel("Nombre d'implications dans les accidents", fontweight='bold')
        ax.set_title(
            f"Répartition des participants aux accidents par Sections du projet\n"
            f"{self.config.road_name}, {self.config.governorate} — Période {self.config.start_year}–{self.config.end_year}",
            fontweight='bold', pad=20
        )
        ax.legend(loc='best', frameon=True, fontsize=8, ncol=2)
        ax.grid(True, alpha=0.3, axis='y', linestyle='--')
        ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
        
        self._save_figure("11_participants_par_pdi.png")
        
        # Figure 12: Temporal evolution by priority POIs
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.flatten()
        
        pdi_accident_counts = df_poi['Sections du projet'].value_counts().head(4)
        
        for idx, (pdi_label, _) in enumerate(pdi_accident_counts.items()):
            if idx >= 4:
                break
            
            ax = axes[idx]
            pdi_subset = df_poi[df_poi['Sections du projet'] == pdi_label]
            top_types_pdi = pdi_subset['Type accident'].value_counts().head(3).index
            
            for acc_type in top_types_pdi:
                type_subset = pdi_subset[pdi_subset['Type accident'] == acc_type]
                yearly = type_subset.groupby('année').size()
                all_years = pd.Series(range(self.config.start_year, self.config.end_year + 1))
                yearly = yearly.reindex(all_years, fill_value=0)
                
                ax.plot(yearly.index, yearly.values, marker='o', linewidth=2,
                       markersize=6, label=acc_type[:20], alpha=0.8)
            
            ax.set_title(f"Sections du projet {pdi_label}", fontweight='bold', pad=10)
            ax.set_xlabel("Année", fontweight='bold')
            ax.set_ylabel("Nombre d'accidents", fontweight='bold')
            ax.set_xticks(range(self.config.start_year, self.config.end_year + 1))
            ax.tick_params(axis='x', rotation=45, labelsize=8)
            ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
            ax.legend(loc='best', frameon=True, fontsize=7)
            ax.grid(True, alpha=0.3, linestyle='--')
        
        for idx in range(len(pdi_accident_counts), 4):
            axes[idx].set_visible(False)
        
        fig.suptitle(
            f"Évolution temporelle des types d'accidents dans les Sections du projet prioritaires\n"
            f"{self.config.road_name}, {self.config.governorate} — Période {self.config.start_year}–{self.config.end_year}",
            fontweight='bold', y=0.98
        )
        
        self._save_figure("12_tendances_types_par_pdi.png")
        
        # Figure 13: Severity analysis
        severity_data = []
        
        for acc_type in df_poi['Type accident'].value_counts().head(10).index:
            type_subset = df_poi[df_poi['Type accident'] == acc_type]
            severity_data.append({
                'Type': acc_type,
                'Accidents': len(type_subset),
                'tues': type_subset['tues'].sum(),
                'blesses': type_subset['blesses'].sum(),
                'Gravité': (type_subset['tues'].sum() * 10 + type_subset['blesses'].sum()) / len(type_subset)
            })
        
        severity_df = pd.DataFrame(severity_data).sort_values('Gravité', ascending=True)
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        y_pos = np.arange(len(severity_df))
        colors_severity = plt.cm.Reds(severity_df['Gravité'] / severity_df['Gravité'].max())
        
        bars = ax.barh(y_pos, severity_df['Gravité'], color=colors_severity,
                      alpha=0.85, edgecolor='black', linewidth=0.8)
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(severity_df['Type'], fontsize=9)
        ax.set_xlabel("Indice de gravité (pondéré : tués×10 + blessés)", fontweight='bold')
        ax.set_title(
            f"Gravité des types d'accidents dans les Sections du projet\n"
            f"{self.config.road_name}, {self.config.governorate} — Période {self.config.start_year}–{self.config.end_year}",
            fontweight='bold', pad=20
        )
        ax.grid(True, alpha=0.3, axis='x', linestyle='--')
        
        for i, row in enumerate(severity_df.itertuples()):
            ax.text(row.Gravité + 0.1, i,
                   f"{int(row.Accidents)} acc. | {int(row.tues)}M {int(row.blesses)}B",
                   va='center', fontsize=7)
        
        self._save_figure("13_gravite_types_pdi.png")
        
        
    def plot_cause_participant_analysis(self, df: pd.DataFrame):
        """Analyse de la corrélation entre causes et participants aux accidents"""
        if 'causes' not in df.columns or df['causes'].isna().all():
            print("  Avertissement: Données insuffisantes pour l'analyse cause-participant")
            return
        if 'Type accident' not in df.columns or df['Type accident'].isna().all():
            print("  Avertissement: Données insuffisantes pour l'analyse cause-participant")
            return
        
        from collections import Counter
        
        # Clean data
        df_clean = df[(df['causes'].notna()) & (df['Type accident'].notna())].copy()
        
        if df_clean.empty:
            print("  Avertissement: Aucune donnée valide pour l'analyse cause-participant")
            return
        
        # Extract participants from accident types
        def extract_participants(accident_type):
            if pd.isna(accident_type):
                return []
            parts = accident_type.replace('-', ' ').split()
            return [p.strip().lower() for p in parts if len(p.strip()) > 2]
        
        df_clean['participants_list'] = df_clean['Type accident'].apply(extract_participants)
        
        # Participant mapping for cleaner labels
        participant_mapping = {
            'moto': 'Moto',
            'voiture': 'Voiture',
            'pieton': 'Piéton',
            'piéton': 'Piéton',
            'camion': 'Camion',
            'camionnette': 'Camionnette',
            'bus': 'Bus',
            'taxi': 'Taxi',
            # 'lourd': 'Poids lourd', 
            # 'poids': 'Poids lourd',
            'obstacle': 'Obstacle',
        }
        
        # Build cause-participant matrix
        cause_participant_data = []
        
        for _, row in df_clean.iterrows():
            cause = row['causes']
            participants = row['participants_list']
            
            for participant in participants:
                if participant in participant_mapping:
                    clean_participant = participant_mapping[participant]
                    cause_participant_data.append({
                        'cause': cause,
                        'participant': clean_participant
                    })
        
        if not cause_participant_data:
            print("  Avertissement: Aucune correspondance cause-participant trouvée")
            return
        
        cp_df = pd.DataFrame(cause_participant_data)
        
        # Create pivot table
        pivot_cp = cp_df.pivot_table(
            index='participant',
            columns='cause',
            aggfunc='size',
            fill_value=0
        )
        
        # Keep only top causes and participants
        top_causes = cp_df['cause'].value_counts().head(12).index
        top_participants = cp_df['participant'].value_counts().head(10).index
        
        pivot_cp = pivot_cp.loc[
            pivot_cp.index.isin(top_participants),
            pivot_cp.columns.isin(top_causes)
        ]
        
        # Sort by total involvement
        pivot_cp['total'] = pivot_cp.sum(axis=1)
        pivot_cp = pivot_cp.sort_values('total', ascending=True).drop(columns='total')
        
        # Figure 14: Heatmap of causes by participants
        fig, ax = plt.subplots(figsize=(16, 10))
        sns.heatmap(
            pivot_cp,
            cmap="YlOrRd",
            annot=True,
            fmt='d',
            linewidths=0.5,
            linecolor='gray',
            cbar_kws={'label': "Nombre d'implications"},
            ax=ax
        )
        
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
        ax.set_title(
            f"Corrélation entre causes d'accidents et participants\n"
            f"{self.config.road_name}, {self.config.governorate} — Période {self.config.start_year}–{self.config.end_year}",
            fontweight='bold', pad=20
        )
        ax.set_xlabel("Cause de l'accident", fontweight='bold')
        ax.set_ylabel("Type de participant", fontweight='bold')
        
        self._save_figure("14_matrice_cause_participant.png")
        
        # Figure 15: Top cause-participant combinations
        cp_counts = cp_df.groupby(['participant', 'cause']).size().reset_index(name='count')
        cp_counts = cp_counts.sort_values('count', ascending=False).head(15)
        
        fig, ax = plt.subplots(figsize=(14, 8))
        
        # Create combined labels
        cp_counts['label'] = cp_counts['participant'] + ' - ' + cp_counts['cause'].str[:30]
        
        colors_combo = plt.cm.RdYlBu_r(np.linspace(0.3, 0.9, len(cp_counts)))
        
        bars = ax.barh(range(len(cp_counts)), cp_counts['count'],
                      color=colors_combo, alpha=0.85, edgecolor='black', linewidth=0.8)
        
        ax.set_yticks(range(len(cp_counts)))
        ax.set_yticklabels(cp_counts['label'], fontsize=9)
        ax.set_xlabel("Nombre d'occurrences", fontweight='bold')
        ax.set_title(
            f"Combinaisons cause-participant les plus fréquentes\n"
            f"{self.config.road_name}, {self.config.governorate} — Période {self.config.start_year}–{self.config.end_year}",
            fontweight='bold', pad=20
        )
        ax.grid(True, alpha=0.3, axis='x', linestyle='--')
        ax.invert_yaxis()
        
        for i, val in enumerate(cp_counts['count']):
            ax.text(val + 0.3, i, f'{int(val)}', va='center', fontsize=8, fontweight='bold')
        
        self._save_figure("15_top_combinaisons_cause_participant.png")
        
        # Figure 16: Participant risk profiles (normalized by cause)
        # Show what % of each cause involves each participant
        pivot_normalized = pivot_cp.div(pivot_cp.sum(axis=0), axis=1) * 100
        
        fig, ax = plt.subplots(figsize=(16, 10))
        sns.heatmap(
            pivot_normalized,
            cmap="RdYlGn_r",
            annot=True,
            fmt='.1f',
            linewidths=0.5,
            linecolor='gray',
            cbar_kws={'label': "% d'implication dans la cause"},
            ax=ax,
            vmin=0,
            vmax=50
        )
        
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
        ax.set_title(
            f"Pourcentage des participants par cause (% normalisé)\n"
            f"{self.config.road_name}, {self.config.governorate} — Période {self.config.start_year}–{self.config.end_year}",
            fontweight='bold', pad=20
        )
        ax.set_xlabel("Cause de l'accident", fontweight='bold')
        ax.set_ylabel("Type de participant", fontweight='bold')
        
        self._save_figure("16_profil_risque_normalise.png")
        
        # Save detailed statistics
        cp_summary = cp_df.groupby(['participant', 'cause']).size().reset_index(name='count')
        cp_summary = cp_summary.sort_values(['participant', 'count'], ascending=[True, False])
        # cp_summary.to_csv(
        #     self.config.run_dir / "tableau_cause_participant_detail.csv",
        #     index=False,
        #     encoding='utf-8-sig'
        # )


# ===============================
# Analysis Pipeline
# ===============================

class RoadSafetyAnalysis:
    """Main analysis orchestrator"""
    
    def __init__(self, config: Config):
        self.config = config
        self.visualizer = Visualizer(config)
        self.data_loader = DataLoader()
        self.segment_detector = SegmentDetector()
        self.poi_analyzer = POIAnalyzer()
    
    def run(self):
        """Execute complete analysis pipeline"""
        print(f"\n{'='*70}")
        print(f"ANALYSE DE SÉCURITÉ ROUTIÈRE — {self.config.road_name}")
        print(f"{'='*70}")
        print(f"Gouvernorat: {self.config.governorate}")
        print(f"Période: {self.config.start_year}–{self.config.end_year}")
        print(f"Répertoire: {self.config.run_dir}")
        print(f"{'='*70}\n")
        
        # Load data
        df = self.data_loader.load_and_filter(self.config)
        df.to_csv(self.config.run_dir / f"Dataset_{self.config.road_name}.csv")
        df.to_excel(self.config.run_dir / f"Dataset_{self.config.road_name}.xlsx")
        print(f"Chargement: {len(df)} accidents recensés")
        
        # Analyze POIs
        poi_stats = self.poi_analyzer.analyze_pois(df, self.config.handpicked_pois)
        print(f"Analyse: {len(poi_stats)} Sections du projet évaluées")
        
        # Generate visualizations
        print("\nGénération des visualisations...")
        self.visualizer.plot_kde_density(df)
        print("  Figure 1: Densité KDE")
        
        self.visualizer.plot_histogram(df)
        print("  Figure 2: Distribution spatiale")
        
        self.visualizer.plot_poi_statistics(poi_stats)
        print("  Figure 3: Statistiques par PDI")
        
        # Process with different thresholds
        results = {}
        for min_acc in [1, 2]:
            print(f"\n  Traitement avec seuil: {min_acc} accident(s)")
            
            segments = self.segment_detector.detect_segments(df, self.config.bin_size_m, min_acc)
            segments_filtered = self.segment_detector.filter_by_pois(segments, self.config.handpicked_pois)
            print(f"    Détecté: {len(segments_filtered)} segments (seuil >= {min_acc})")
            
            # Basic analysis
            combined_basic = self.poi_analyzer.unify_data(segments_filtered, self.config.handpicked_pois, df)
            self.visualizer.plot_combined_analysis(combined_basic, min_acc, extended=False)
            print(f"    Figure 5{'a' if min_acc == 1 else 'b'}: Analyse de base")
            
            # Extended analysis
            combined_extended = self.poi_analyzer.extend_pois(combined_basic.copy())
            combined_final = self.poi_analyzer.create_pois_from_consecutive(combined_extended)
            self.visualizer.plot_combined_analysis(combined_final, min_acc, extended=True)
            print(f"    Figure 6{'a' if min_acc == 1 else 'b'}: Analyse approfondie")
            
            results[min_acc] = {
                'segments': segments_filtered,
                'combined': combined_final
            }
        
        # Temporal trends
        print(f"\n  Génération des tendances temporelles...")
        self.visualizer.plot_yearly_trends(df, self.config.handpicked_pois)
        print(f"  Figures 6+: Tendances par PDI")
        
        # Cause analysis
        self.visualizer.plot_causes_heatmap(df, self.config.handpicked_pois)
        print("  Figure 7: Matrice de causalité par PDI")
        
        # Accident type analysis
        self.visualizer.plot_accident_types_analysis(df)
        print("  Figure 8: Analyse des types d'accidents")
        print("  Figure 9: Tendances temporelles des types")
        
        # POI-specific type analysis
        self.visualizer.plot_poi_accident_types(df, self.config.handpicked_pois)
        print("  Figure 10: Matrice des types par PDI")
        print("  Figure 11: Participants par PDI")
        print("  Figure 12: Tendances temporelles par PDI prioritaires")
        print("  Figure 13: Gravité par type dans les PDI")
        
        self.visualizer.plot_cause_participant_analysis(df)
        
        # Save results
        # poi_stats.to_csv(self.config.run_dir / "tableau_pdi_statistiques.csv", index=False, encoding='utf-8-sig')
        # results[1]['combined'].to_csv(self.config.run_dir / "tableau_zones_accidentogenes_seuil1.csv", 
        #                                index=False, encoding='utf-8-sig')
        # results[2]['combined'].to_csv(self.config.run_dir / "tableau_zones_accidentogenes_seuil2.csv",
        #                                index=False, encoding='utf-8-sig')
        
        print(f"\n{'='*70}")
        print(f"ANALYSE TERMINÉE")
        print(f"Résultats: {self.config.run_dir}")
        print(f"Graphiques générés: 13+ (incluant tendances par PDI)")
        print(f"Fichiers CSV: 3")
        print(f"{'='*70}\n")
        
        return df, results, poi_stats


# ===============================
# Main Entry Point
# ===============================

if __name__ == "__main__":
    import sys
    from road_configs import ALL_ROAD_CONFIGS

    route = sys.argv[1].lower() if len(sys.argv) > 1 else "all"

    if route != "all" and route not in ALL_ROAD_CONFIGS:
        print(
            f"Route '{route}' not recognized.\n"
            f"Available routes: {', '.join(sorted(ALL_ROAD_CONFIGS.keys()))}"
        )
        sys.exit(1)

    routes_to_run = (
        ALL_ROAD_CONFIGS.keys()
        if route == "all"
        else [route]
    )

    for route_name in routes_to_run:
        try:
            print(f"\n🚧 Analyzing route: {route_name.upper()}")

            config_dict = ALL_ROAD_CONFIGS[route_name]
            config = Config(**config_dict)

            analysis = RoadSafetyAnalysis(config)
            df, results, poi_stats = analysis.run()
        except:
            pass
        
        
