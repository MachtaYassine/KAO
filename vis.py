import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import KernelDensity
from pathlib import Path
from datetime import datetime

# ===============================
# Configuration
# ===============================
COLORS = {
    'segments': '#E63946',           # Red - isolated segments
    'pdi_predefinis': '#457B9D',     # Blue - predefined Sections du projet
    'pdi_etendus': '#2A9D8F',        # Teal - extended Sections du projet
    'pdi_crees': '#F4A261',          # Orange - created Sections du projet
}
class Config:
    def __init__(self, json_path, road_pattern, governorate, road_name="RN7",
                 start_year=2015, end_year=2024, bin_size_m=1000, 
                 kde_bandwidth=1500, handpicked_pois=None, output_dir="resultats"):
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
        """Create output directory structure"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = self.output_dir / f"{self.road_name}_{self.governorate}_{timestamp}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        
        # Save config
        with open(self.run_dir / "config.txt", "w", encoding="utf-8") as f:
            f.write(f"Route: {self.road_name}\n")
            f.write(f"Gouvernorat: {self.governorate}\n")
            f.write(f"Période: {self.start_year}-{self.end_year}\n")
            f.write(f"Taille de segment: {self.bin_size_m}m\n")
            f.write(f"Bande passante KDE: {self.kde_bandwidth}m\n")
            f.write(f"Points d'intérêt prédéfinis: {len(self.handpicked_pois)}\n")

# ===============================
# Data Loading & Processing
# ===============================
def load_and_filter_data(config):
    """Chargement et filtrage des données d'accidents"""
    with open(config.json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    
    df = pd.DataFrame(raw["accidents"])
    df = df[df["Lieu"].str.contains(config.road_pattern, case=False, na=False, regex=True)]
    df = df[df["Gouvernorat"].str.contains(config.governorate, case=False, na=False)]
    
    # Parse position and date
    df["position_m"] = pd.to_numeric(df["klm"], errors="coerce") * 1000
    df = df.dropna(subset=["position_m"])
    df["date"] = pd.to_datetime(df["Date complete"], errors="coerce")
    df["année"] = df["date"].dt.year
    df = df[(df["année"] >= config.start_year) & (df["année"] <= config.end_year)]
    df["mois"] = df["date"].dt.month
    df["heure"] = pd.to_numeric(df["Heure"], errors="coerce")
    df["blesses"] = pd.to_numeric(df["Blesses"], errors="coerce").fillna(0)
    df["tues"] = pd.to_numeric(df["Tues"], errors="coerce").fillna(0)
    df["km_floor"] = np.floor(df["position_m"] / 1000).astype(int)
    df["km_ceil"] = np.ceil(df["position_m"] / 1000).astype(int)
    
    return df

# ===============================
# Segment Detection
# ===============================
def detect_top_segments(df, bin_size_m=1000, min_accidents=1):
    """Détection des sections accidentogènes avec blessures et mortalité"""
    df["km_segment"] = (df["position_m"] // bin_size_m) * bin_size_m
    segment_stats = df.groupby("km_segment").agg({
        "Num accident": "count",
        "blesses": "sum",
        "tues": "sum"
    }).rename(columns={"Num accident": "Nombre d'accidents"}).sort_values("Nombre d'accidents", ascending=False)

    top_segments_df = segment_stats.reset_index()
    top_segments_df = top_segments_df[top_segments_df["Nombre d'accidents"] >= min_accidents]
    top_segments_df["Segment (pk)"] = top_segments_df["km_segment"] / 1000
    top_segments_df["Segment suivant (pk)"] = top_segments_df["Segment (pk)"] + bin_size_m / 1000

    return top_segments_df


def filter_segments_excluding_pois(top_segments_df, pois):
    """Élimination des sections chevauchant les POI prédéfinis"""
    poi_segments = []
    for start_m, end_m in pois:
        poi_segments.extend(range(int(np.floor(start_m/1000)), int(np.ceil(end_m/1000))+1))
    
    top_segments_df["Segment_range"] = top_segments_df.apply(
        lambda row: list(range(int(row["Segment (pk)"]), int(row["Segment suivant (pk)"]))), axis=1
    )
    top_segments_df["overlap_poi"] = top_segments_df["Segment_range"].apply(
        lambda seg_range: any(km in poi_segments for km in seg_range)
    )
    
    return top_segments_df[~top_segments_df["overlap_poi"]]

# ===============================
# POI Analysis
# ===============================
def analyze_pois(df, pois):
    """Analyse statistique des points d'intérêt dangereusement accidentogènes (Sections du projet)"""
    poi_stats = []
    for start_m, end_m in pois:
        start_km, end_km = int(np.floor(start_m/1000)), int(np.ceil(end_m/1000))
        subset = df[((df["km_floor"] >= start_km) & (df["km_floor"] <= end_km)) | 
                    ((df["km_ceil"] >= start_km) & (df["km_ceil"] <= end_km))]
        poi_stats.append({
            "Sections du projet (pk)": f"{start_km}–{end_km}" if start_km!=end_km else f"{start_km}",  # Changed from "POI (pk)"
            "Accidents": len(subset),
            "blesses": int(subset["blesses"].sum()),
            "tues": int(subset["tues"].sum())
        })
    return pd.DataFrame(poi_stats)

# ===============================
# POI Merging & Extension
# ===============================
def unify_data(top_segments_df, pois, df):
    """Unification des sections et Sections du projet en format standardisé"""
    segments = [{'km': int(row["Segment (pk)"]), 'km_end': None, 
                 'label': f"{int(row['Segment (pk)'])}", 
                 'accidents': row["Nombre d'accidents"], 
                 'blesses': row["blesses"],
                 'tues': row["tues"],
                 'source': 'Segments', 'is_range': False}  
                for _, row in top_segments_df.iterrows()]
    
    pois_unified = []
    for start_m, end_m in pois:
        start_km, end_km = int(np.floor(start_m/1000)), int(np.ceil(end_m/1000))
        subset = df[((df["km_floor"] >= start_km) & (df["km_floor"] <= end_km)) | 
                    ((df["km_ceil"] >= start_km) & (df["km_ceil"] <= end_km))] # kinda useless to have km ciel and floor for dataset values as we know itll be integer kms. only POis are flot kms
        pois_unified.append({
            'km': start_km, 'km_end': end_km, 
            "label": f"{start_km}–{end_km}" if start_km!=end_km else f"{start_km}",  # Changed from "POI (pk)"
            "accidents": len(subset),
            "blesses": int(subset["blesses"].sum()),
            "tues": int(subset["tues"].sum()),
            'source': 'Sections du projet', 'is_range': start_km!= end_km
        })
    
    return pd.DataFrame(segments + pois_unified)

def extend_pois(df):
    """Extension des Sections du projet avec segments adjacents"""
    df_extended, extended_indices = df.copy(), []
    
    for i, poi_row in df_extended[df_extended['is_range']].iterrows():
        adjacent = [(j, seg_row['km'], seg_row['accidents'], seg_row['blesses'],seg_row['tues']) 
                   for j, seg_row in df_extended[~df_extended['is_range']].iterrows()
                   if j not in extended_indices and 
                   seg_row['km'] in [poi_row['km']-1, poi_row['km_end']+1]]
        
        if adjacent:
            new_start, new_end = poi_row['km'], poi_row['km_end']
            new_accidents = poi_row['accidents']
            new_blesses= poi_row['blesses']
            new_tues= poi_row['tues']
            for seg_idx, seg_km, seg_accidents, seg_blesses, seg_tues in adjacent:
                new_start, new_end = min(new_start, seg_km), max(new_end, seg_km)
                new_accidents += seg_accidents
                new_blesses+= seg_blesses
                new_tues+= seg_tues
                extended_indices.append(seg_idx)
            
            df_extended.at[i, 'km'] = new_start
            df_extended.at[i, 'km_end'] = new_end
            df_extended.at[i, 'label'] = f"{new_start}–{new_end}" if new_start!= new_end else f"{new_start}"
            df_extended.at[i, 'accidents'] = new_accidents
            df_extended.at[i, 'blesses'] = new_blesses
            df_extended.at[i, 'tues'] = new_tues
            df_extended.at[i, 'source'] = 'Sections du projet étendus'  # Changed from 'POIs extended'
    
    return df_extended.drop(extended_indices).reset_index(drop=True)

def create_pois_from_consecutive(df):
    """Création de Sections du projet à partir de sections consécutifs"""
    segments = df[~df['is_range']].sort_values('km')
    new_pois, used_indices = [], []
    
    i = 0
    while i < len(segments):
        group, idx = [segments.iloc[i]], [segments.index[i]]
        j = i + 1
        while j < len(segments) and segments.iloc[j]['km'] == group[-1]['km'] + 1:
            group.append(segments.iloc[j])
            idx.append(segments.index[j])
            j += 1
        
        if len(group) >= 2:
            new_pois.append({'km': group[0]['km'], 'km_end': group[-1]['km'],
                           'label': f"{group[0]['km']}–{group[-1]['km']}",
                           'accidents': sum(s['accidents'] for s in group),
                           'blesses': sum(s['blesses'] for s in group),
                           'tues': sum(s['tues'] for s in group),
                           'source': 'Sections du projet créés', 'is_range': True})  # Changed
            used_indices.extend(idx)
        i = j if j > i + 1 else i + 1
    
    df = df.drop(used_indices)
    return pd.concat([df, pd.DataFrame(new_pois)], ignore_index=True) if new_pois else df

def check_overlaps(df):
    """Vérification de l'absence de chevauchements"""
    for i, r1 in df.iterrows():
        for j, r2 in df.iterrows():
            if i >= j: continue
            if not r1['is_range'] and r2['is_range'] and r2['km'] <= r1['km'] <= r2['km_end']:
                return f"Valeur {r1['label']} dans l'intervalle {r2['label']}"
            if r1['is_range'] and r2['is_range'] and not (r1['km_end'] < r2['km'] or r2['km_end'] < r1['km']):
                return f"Chevauchement entre {r1['label']} et {r2['label']}"
    return None

# ===============================
# Visualization Functions
# ===============================
def plot_kde_density(df, config):
    """Figure 1: Densité spatiale des accidents (Kernel Density Estimation)"""
    X = df[["position_m"]].values
    kde = KernelDensity(kernel="gaussian", bandwidth=config.kde_bandwidth)
    kde.fit(X)
    
    x_grid = np.linspace(X.min(), X.max(), 2000).reshape(-1, 1)
    densité = np.exp(kde.score_samples(x_grid))
    
    plt.figure(figsize=(14, 6))
    plt.plot(x_grid / 1000, densité, linewidth=2, color='#2E86AB')
    plt.xlabel("Point kilométrique (pk)", fontsize=12, fontweight='bold')
    plt.ylabel("Densité d'accidents (unité arbitraire)", fontsize=12, fontweight='bold')
    plt.title(f"Estimation de densité par noyau (KDE) — {config.road_name}, {config.governorate}\n"
              f"Période {config.start_year}–{config.end_year}", 
              fontsize=14, fontweight='bold', pad=20)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(config.run_dir / "01_densite_kde.png", dpi=300, bbox_inches='tight')
    plt.close()

def plot_histogram(df, config):
    """Figure 2: Distribution spatiale des accidents"""
    plt.figure(figsize=(14, 6))
    plt.hist(df["position_m"] / 1000, bins=50, color='#A23B72', alpha=0.7, edgecolor='black')
    plt.xlabel("Point kilométrique (pk)", fontsize=12, fontweight='bold')
    plt.ylabel("Nombre d'accidents", fontsize=12, fontweight='bold')
    plt.title(f"Distribution spatiale des accidents — {config.road_name}, {config.governorate}\n"
              f"Période {config.start_year}–{config.end_year}",
              fontsize=14, fontweight='bold', pad=20)
    plt.grid(True, alpha=0.3, axis='y', linestyle='--')
    plt.tight_layout()
    plt.savefig(config.run_dir / "02_distribution_spatiale.png", dpi=300, bbox_inches='tight')
    plt.close()

def plot_poi_accidents(poi_df, config):
    """Figure 3: Accidents, blessés et morts par sections kilométriques du projet"""
    fig, ax1 = plt.subplots(figsize=(12, 6))

    # Barres pour les accidents
    sns.barplot(data=poi_df, x="Sections du projet (pk)", y="Accidents",
                color=COLORS['pdi_predefinis'], edgecolor='black', ax=ax1, alpha=0.7)

    # Ligne pour les blessés (échelle secondaire)
    ax2 = ax1.twinx()
    sns.lineplot(data=poi_df, x="Sections du projet (pk)", y="blesses",
                 color='red', marker='o', ax=ax2, label="Blessés")
    ax2.set_ylabel("Nombre de blessés", fontsize=12, fontweight='bold', color='red')
    ax2.tick_params(axis='y', labelcolor='red')

    # Ligne pour les morts (échelle secondaire)
    sns.lineplot(data=poi_df, x="Sections du projet (pk)", y="tues",
                 color='black', marker='x', ax=ax2, label="Morts")
    ax2.legend(loc='upper right', frameon=True, shadow=True)
    ax2.grid(False)
    # Configuration des axes
    ax1.set_xlabel("Sections du projet (pk)", fontsize=12, fontweight='bold')
    ax1.set_ylabel("Nombre d'accidents", fontsize=12, fontweight='bold')
    ax1.set_title(f"Accidentalité, blessures et mortalité par sections kilométriques du projet\n"
                  f"{config.road_name}, {config.governorate} — Période {config.start_year}–{config.end_year}",
                  fontsize=14, fontweight='bold', pad=20)
    ax1.grid(True, alpha=0.3, axis='y', linestyle='--')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(config.run_dir / "03_accidents_blessures_mortalite_par_pdi.png", dpi=300, bbox_inches='tight')
    plt.close()


def plot_segments_vs_pois(top_segments_filtered, poi_df, config, min_acc):
    """Figure 4: Comparaison segments détectés vs Sections du projet"""
    plt.figure(figsize=(14, 6))
    
    sns.barplot(data=top_segments_filtered, x="Segment (pk)", y="Nombre d'accidents",
                color=COLORS['segments'], label="PKs détectés (ONSR)", edgecolor='black')
    sns.barplot(data=poi_df, x="Sections du projet (pk)", y="Accidents",
                color=COLORS['pdi_predefinis'], alpha=0.9, label="Sections du projet", edgecolor='black')
    
    plt.xlabel("Segment / Point d'intérêt dangereusement accidentogène (pk)", fontsize=12, fontweight='bold')
    plt.ylabel("Nombre d'accidents", fontsize=12, fontweight='bold')
    plt.title(f"Analyse comparative : PKs accidentogènes (n° accidents >= {min_acc}) vs Sections du projet\n"
              f"{config.road_name}, {config.governorate} — Période {config.start_year}–{config.end_year}",
              fontsize=14, fontweight='bold', pad=20)
    plt.xticks(rotation=45, ha='right')
    plt.legend(loc='upper right', frameon=True, shadow=True)
    plt.grid(True, alpha=0.3, axis='y', linestyle='--')
    plt.tight_layout()
    plt.savefig(config.run_dir / "04_comparaison_segments_pdi.png", dpi=300, bbox_inches='tight')
    plt.close()

def plot_combined_basic(combined_df, config, min_accidents):
    """Figure 5a/5b: Vue consolidée — Segments et Sections du projet (seuil minimum) avec uniquement les barres pour les accidents"""
    df_sorted = combined_df.sort_values('km').reset_index(drop=True)

    # Mapping des couleurs
    color_mapping = {
        'Segments': COLORS['segments'],
        'Sections du projet': COLORS['pdi_predefinis'],
        # 'Sections du projet étendus': COLORS['pdi_etendus'],
        # 'Sections du projet créés': COLORS['pdi_crees']
    }
    colors = df_sorted['source'].map(color_mapping).fillna(COLORS['segments'])

    # Graphique avec uniquement les barres
    fig,ax= plt.subplots(figsize=(14, 6))
    ax.bar(range(len(df_sorted)), df_sorted['accidents'], color=colors, alpha=0.85, edgecolor='black', linewidth=0.8)
    ax.set_xticks(range(len(df_sorted)))
    ax.set_xticklabels(df_sorted['label'], rotation=45, ha='right')
    ax.set_xlabel("Localisation (pk)", fontsize=12, fontweight='bold')
    ax.set_ylabel("Nombre d'accidents", fontsize=12, fontweight='bold')
    ax.set_title(f"Zones accidentogènes identifiées (seuil ≥ {min_accidents} accident{'s' if min_accidents > 1 else ''})\n"
              f"{config.road_name}, {config.governorate} — Période {config.start_year}–{config.end_year}",
              fontsize=14, fontweight='bold', pad=20)

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor=COLORS['segments'], alpha=0.85, edgecolor='black', label='PKs détectés (ONSR)'),
        Patch(facecolor=COLORS['pdi_predefinis'], alpha=0.85, edgecolor='black', label='Sections du projet'),
        # Patch(facecolor=COLORS['pdi_etendus'], alpha=0.85, edgecolor='black', label='Sections du projet étendus'),
        # Patch(facecolor=COLORS['pdi_crees'], alpha=0.85, edgecolor='black', label='Sections créées')
    ]
    ax.legend(handles=legend_handles, loc='upper right', frameon=True, shadow=True,fontsize=8)
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    plt.tight_layout()

    filename_bars = f"05{'a' if min_accidents == 1 else 'b'}_zones_accidentogenes_seuil{min_accidents}_barres.png"
    plt.savefig(config.run_dir / filename_bars, dpi=300, bbox_inches='tight')
    plt.close()
        # Graphique avec barres et lignes
    fig, ax1 = plt.subplots(figsize=(14, 6))

    # Barres pour les accidents
    ax1.bar(range(len(df_sorted)), df_sorted['accidents'], color=colors, alpha=0.85, edgecolor='black', linewidth=0.8)
    ax1.set_xticks(range(len(df_sorted)))
    ax1.set_xticklabels(df_sorted['label'], rotation=45, ha='right')
    ax1.set_xlabel("Localisation (pk)", fontsize=12, fontweight='bold')
    ax1.set_ylabel("Nombre d'accidents", fontsize=12, fontweight='bold')
    ax1.set_title(f"Zones accidentogènes identifiées (seuil ≥ {min_accidents} accident{'s' if min_accidents > 1 else ''})\n"
                  f"{config.road_name}, {config.governorate} — Période {config.start_year}–{config.end_year}",
                  fontsize=14, fontweight='bold', pad=20)

    # Légende pour les barres
    ax1.legend(handles=legend_handles, loc='upper left', frameon=True, shadow=True)

    # Axe secondaire pour les lignes (blessés et morts)
    ax2 = ax1.twinx()
    sns.lineplot(x=range(len(df_sorted)), y=df_sorted['blesses'], color='red', marker='o', ax=ax2, label='Blessés')
    sns.lineplot(x=range(len(df_sorted)), y=df_sorted['tues'], color='black', marker='x', ax=ax2, label='Morts')
    ax2.set_ylabel("Nombre de blessés/morts", fontsize=12, fontweight='bold', color='red')
    ax2.tick_params(axis='y', labelcolor='red')
    ax2.legend(loc='upper right', frameon=True, shadow=True,fontsize=8)
    ax2.grid(False)
    ax1.grid(True, alpha=0.3, axis='y', linestyle='--')
    plt.tight_layout()

    filename_lines = f"05{'a' if min_accidents == 1 else 'b'}_zones_accidentogenes_seuil{min_accidents}_barres_lignes.png"
    plt.savefig(config.run_dir / filename_lines, dpi=300, bbox_inches='tight')
    plt.close()



def plot_combined_extended(combined_df, config, min_accidents):
    """Figure 6a/6b: Analyse avancée — Zones accidentogènes étendues (seuil minimum) avec uniquement les barres pour les accidents"""
    df_sorted = combined_df.sort_values('km').reset_index(drop=True)

    # Mapping des couleurs
    color_mapping = {
        'Segments': COLORS['segments'],
        'Sections du projet': COLORS['pdi_predefinis'],
        'Sections du projet étendus': COLORS['pdi_etendus'],
        'Sections du projet créés': COLORS['pdi_crees']
    }
    colors = df_sorted['source'].map(color_mapping).fillna(COLORS['segments'])

    # Graphique avec uniquement les barres
    plt.figure(figsize=(14, 6))
    plt.bar(range(len(df_sorted)), df_sorted['accidents'], color=colors, alpha=0.85, edgecolor='black', linewidth=0.8)
    plt.xticks(range(len(df_sorted)), df_sorted['label'], rotation=45, ha='right')
    plt.xlabel("Localisation (pk)", fontsize=12, fontweight='bold')
    plt.ylabel("Nombre d'accidents", fontsize=12, fontweight='bold')
    plt.title(f"Zones accidentogènes — Analyse approfondie (seuil ≥ {min_accidents} accident{'s' if min_accidents > 1 else ''})\n"
              f"{config.road_name}, {config.governorate} — Période {config.start_year}–{config.end_year}",
              fontsize=14, fontweight='bold', pad=20)

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor=COLORS['segments'], alpha=0.85, edgecolor='black', label='PKs détectés isolés (ONSR)'),
        Patch(facecolor=COLORS['pdi_predefinis'], alpha=0.85, edgecolor='black', label='Sections du projet'),
        Patch(facecolor=COLORS['pdi_etendus'], alpha=0.85, edgecolor='black', label='Sections du projet étendus avec PKs voisins (ONSR)'),
        Patch(facecolor=COLORS['pdi_crees'], alpha=0.85, edgecolor='black', label='Sections créées suite à agglomération de PKs détectés')
    ]
    plt.legend(handles=legend_handles, loc='upper right', frameon=True, shadow=True, fontsize=8)
    plt.grid(True, alpha=0.3, axis='y', linestyle='--')
    plt.tight_layout()

    filename_bars = f"06{'a' if min_accidents == 1 else 'b'}_zones_accidentogenes_etendues_seuil{min_accidents}_barres.png"
    plt.savefig(config.run_dir / filename_bars, dpi=300, bbox_inches='tight')
    plt.close()
        # Graphique avec barres et lignes
    fig, ax1 = plt.subplots(figsize=(14, 6))

    # Barres pour les accidents
    ax1.bar(range(len(df_sorted)), df_sorted['accidents'], color=colors, alpha=0.85, edgecolor='black', linewidth=0.8)
    ax1.set_xticks(range(len(df_sorted)))
    ax1.set_xticklabels(df_sorted['label'], rotation=45, ha='right')
    ax1.set_xlabel("Localisation (pk)", fontsize=12, fontweight='bold')
    ax1.set_ylabel("Nombre d'accidents", fontsize=12, fontweight='bold')
    ax1.set_title(f"Zones accidentogènes — Analyse approfondie (seuil ≥ {min_accidents} accident{'s' if min_accidents > 1 else ''})\n"
                  f"{config.road_name}, {config.governorate} — Période {config.start_year}–{config.end_year}",
                  fontsize=14, fontweight='bold', pad=20)

    # Légende pour les barres
    

    # Axe secondaire pour les lignes (blessés et morts)
    ax2 = ax1.twinx()
    sns.lineplot(x=range(len(df_sorted)), y=df_sorted['blesses'], color='red', marker='o', ax=ax2, label='Blessés')
    sns.lineplot(x=range(len(df_sorted)), y=df_sorted['tues'], color='black', marker='x', ax=ax2, label='Morts')
    ax2.set_ylabel("Nombre de blessés/morts", fontsize=12, fontweight='bold', color='red')
    ax2.tick_params(axis='y', labelcolor='red')
    ax2.legend(loc='upper right', frameon=True, shadow=True)
    ax2.grid(False)

    ax1.grid(True, alpha=0.3, axis='y', linestyle='--',zorder=0)
    ax1.legend(handles=legend_handles, loc='upper left', frameon=True, shadow=True, fontsize=8)
    plt.tight_layout()

    filename_lines = f"06{'a' if min_accidents == 1 else 'b'}_zones_accidentogenes_etendues_seuil{min_accidents}_barres_lignes.png"
    plt.savefig(config.run_dir / filename_lines, dpi=300, bbox_inches='tight')
    plt.close()



def plot_yearly_trends(df, pois, config):
    """Figure 7-N: Tendances annuelles par Sections du projet"""
    for idx, (start, end) in enumerate(pois, 1):
        start_km = int(np.floor(start / 1000))
        end_km = int(np.ceil(end / 1000))
        
        subset = df[((df["km_floor"] >= start_km) & (df["km_floor"] <= end_km)) |
                    ((df["km_ceil"] >= start_km) & (df["km_ceil"] <= end_km))]
        
        yearly_counts = subset.groupby("année").size()
        all_years = pd.Series(range(config.start_year, config.end_year + 1), name="année")
        yearly_counts = yearly_counts.reindex(all_years, fill_value=0)
        
        plt.figure(figsize=(10, 5))
        plt.plot(yearly_counts.index, yearly_counts.values, marker='o', linewidth=2.5, 
                markersize=9, color='#1D3557', markerfacecolor=COLORS['pdi_predefinis'], 
                markeredgewidth=2, markeredgecolor='#1D3557')
        
        plt.title(f"Évolution temporelle de l'accidentalité — Sections du projet {start_km}–{end_km} (pks)\n" if start_km != end_km else f"Évolution temporelle de l'accidentalité — Sections du projet {start_km} (pks)\n"
                 f"{config.road_name}, {config.governorate}",
                 fontsize=13, fontweight='bold', pad=15)
        plt.xlabel("Année", fontsize=11, fontweight='bold')
        plt.ylabel("Nombre d'accidents", fontsize=11, fontweight='bold')
        plt.xticks(range(config.start_year, config.end_year + 1), rotation=45)
        plt.gca().yaxis.set_major_locator(plt.MaxNLocator(integer=True))
        plt.grid(True, alpha=0.3, linestyle='--')
        plt.tight_layout()
        plt.savefig(config.run_dir / f"07_{idx:02d}_tendance_pdi_{start_km}_{end_km}km.png", 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
def plot_causes_heatmap(df, pois, config):
    """Figure 8: Matrice de causalité par Sections du projet"""
    def get_poi_label(position):
        for start, end in pois:
            start_km, end_km = int(np.floor(start/1000)), int(np.ceil(end/1000))
            if start_km * 1000 <= position <= end_km * 1000:
                return f"{start_km}–{end_km}" if start_km!=end_km else f"{start_km}"
        return None
    
    df['Sections du projet'] = df['position_m'].apply(get_poi_label)
    df_poi = df[df['Sections du projet'].notna()].copy()
    
    if len(df_poi) == 0 or 'causes' not in df_poi.columns:
        print("⚠️ Données insuffisantes pour la matrice de causalité")
        return
    
    pivot = df_poi.pivot_table(index="Sections du projet", columns="causes", values="Num accident",
                                aggfunc="count", fill_value=0)
    
    pivot["sort_key"] = pivot.index.to_series().str.extract(r"^(\d+)")[0].astype(int)
    pivot = pivot.sort_values("sort_key")
    pivot = pivot.drop(columns="sort_key")

    plt.figure(figsize=(16, max(12, len(pivot))))
    ax = sns.heatmap(pivot, cmap="RdYlBu_r", annot=True, fmt='d', 
                     cbar_kws={'label': "Nombre d'accidents"},
                     linewidths=0.5, linecolor='gray')
    
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    ax.tick_params(axis="x", pad=2)
    
    plt.title(f"Matrice de causalité des accidents par sections kilométrique du projet\n"
             f"{config.road_name}, {config.governorate} — Période {config.start_year}–{config.end_year}",
             fontsize=14, fontweight='bold', pad=20)
    plt.xlabel("Facteur causal", fontsize=12, fontweight='bold')
    plt.ylabel("Sections du projet (pk)", fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(config.run_dir / "08_matrice_causalite_pdi.png", dpi=300, bbox_inches='tight')
    plt.close()
    
def plot_accident_types_analysis(df, config):
    """Figure 9: Analyse des types d'accidents et participants"""
    
    if 'Type accident' not in df.columns or df['Type accident'].isna().all():
        print("⚠️ Données insuffisantes pour l'analyse des types d'accidents")
        return
    
    # Clean and parse accident types
    df_clean = df[df['Type accident'].notna()].copy()
    
    # Extract all vehicle/participant types from accident descriptions
    from collections import Counter
    participants = []
    
    for accident_type in df_clean['Type accident']:
        # Split by common separators and clean
        parts = accident_type.replace('-', ' ').split()
        participants.extend([p.strip().lower() for p in parts if len(p.strip()) > 2])
    
    participant_counts = Counter(participants)
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
    
    # === LEFT PLOT: Top accident types ===
    type_counts = df_clean['Type accident'].value_counts().head(15)
    
    # Use emoji/icons for common types (fallback to text if not available)
    type_labels = []
    for t in type_counts.index:
        t_lower = t.lower()
        if 'moto' in t_lower and 'voiture' in t_lower:
            icon = '🏍️🚗'
        elif 'moto' in t_lower and 'camion' in t_lower:
            icon = '🏍️🚚'
        elif 'pieton' in t_lower or 'piéton' in t_lower:
            icon = '🚶'
        elif 'moto' in t_lower:
            icon = '🏍️'
        elif 'voiture' in t_lower:
            icon = '🚗'
        elif 'camion' in t_lower or 'poids' in t_lower:
            icon = '🚚'
        elif 'bus' in t_lower:
            icon = '🚌'
        elif 'taxi' in t_lower:
            icon = '🚕'
        elif 'renversement' in t_lower:
            icon = '↻'
        elif 'obstacle' in t_lower:
            icon = '⚠️'
        else:
            icon = '•'
        type_labels.append(f"{t}")
    
    bars1 = ax1.barh(range(len(type_counts)), type_counts.values, color=COLORS['segments'], 
                     alpha=0.8, edgecolor='black', linewidth=0.8)
    ax1.set_yticks(range(len(type_counts)))
    ax1.set_yticklabels(type_labels, fontsize=10)
    ax1.set_xlabel("Nombre d'accidents", fontsize=11, fontweight='bold')
    ax1.set_title("Types d'accidents les plus fréquents", fontsize=12, fontweight='bold', pad=10)
    ax1.grid(True, alpha=0.3, axis='x', linestyle='--')
    ax1.invert_yaxis()
    
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars1, type_counts.values)):
        ax1.text(val + 0.3, i, f'{int(val)}', va='center', fontsize=9, fontweight='bold')
    
    # === RIGHT PLOT: Participant frequency ===
    top_participants = dict(participant_counts.most_common(12))
    
    # Map to proper French terms and icons
    participant_mapping = {
        'moto': ('Motocyclette', COLORS['segments']),
        'voiture': ('Voiture', COLORS['pdi_predefinis']),
        'pieton': ('Piéton', COLORS['pdi_etendus']),
        'piéton': ('Piéton', COLORS['pdi_etendus']),
        'camion': ('Camion', COLORS['pdi_crees']),
        'camionnette': ('Camionnette', '#8B4513'),
        'bus': ('Bus', '#FF6B6B'),
        'taxi': ('Taxi', '#FFD93D'),
        'obstacle': ('Obstacle fixe', '#95A5A6'),
        'renversement': ('↻ Renversement', '#E74C3C'),
        'lourd': ('Poids lourd', '#34495E'),
        'poids': ('Poids lourd', '#34495E'),
    }
    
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
    
    # Sort by frequency
    sorted_participants = dict(sorted(cleaned_participants.items(), key=lambda x: x[1], reverse=True))
    
    bars2 = ax2.barh(range(len(sorted_participants)), list(sorted_participants.values()), 
                     color=colors_participants[:len(sorted_participants)], alpha=0.8, 
                     edgecolor='black', linewidth=0.8)
    ax2.set_yticks(range(len(sorted_participants)))
    ax2.set_yticklabels(list(sorted_participants.keys()), fontsize=10)
    ax2.set_xlabel("Fréquence d'implication", fontsize=11, fontweight='bold')
    ax2.set_title("Participants les plus impliqués", fontsize=12, fontweight='bold', pad=10)
    ax2.grid(True, alpha=0.3, axis='x', linestyle='--')
    ax2.invert_yaxis()
    
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars2, sorted_participants.values())):
        ax2.text(val + 0.5, i, f'{int(val)}', va='center', fontsize=9, fontweight='bold')
    
    # Overall title
    fig.suptitle(f"Analyse typologique des accidents — {config.road_name}, {config.governorate}\n"
                 f"Période {config.start_year}–{config.end_year}",
                 fontsize=14, fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(config.run_dir / "09_analyse_types_accidents.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # === Additional analysis: Accident type trends over time ===
    fig, ax = plt.subplots(figsize=(14, 7))
    
    # Get top 5 accident types
    top_5_types = df_clean['Type accident'].value_counts().head(5).index
    
    for acc_type in top_5_types:
        subset = df_clean[df_clean['Type accident'] == acc_type]
        yearly = subset.groupby('année').size()
        all_years = pd.Series(range(config.start_year, config.end_year + 1), name="année")
        yearly = yearly.reindex(all_years, fill_value=0)
        
        # Get icon for legend
        t_lower = acc_type.lower()
        if 'moto' in t_lower and 'voiture' in t_lower:
            label = f"{acc_type}"
        elif 'pieton' in t_lower or 'piéton' in t_lower:
            label = f"{acc_type}"
        elif 'moto' in t_lower:
            label = f"{acc_type}"
        else:
            label = acc_type
        
        ax.plot(yearly.index, yearly.values, marker='o', linewidth=2.5, 
               markersize=7, label=label, alpha=0.8)
    
    ax.set_xlabel("Année", fontsize=12, fontweight='bold')
    ax.set_ylabel("Nombre d'accidents", fontsize=12, fontweight='bold')
    ax.set_title(f"Évolution temporelle des principaux types d'accidents\n"
                f"{config.road_name}, {config.governorate} — Période {config.start_year}–{config.end_year}",
                fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(range(config.start_year, config.end_year + 1))
    ax.tick_params(axis='x', rotation=45)
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.legend(loc='best', frameon=True, shadow=True, fontsize=9)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig(config.run_dir / "10_tendance_types_accidents.png", dpi=300, bbox_inches='tight')
    plt.close()
    
def plot_pdi_accident_types_analysis(df, pois, config):
    """Figure 11–14: Analyse des types d'accidents spécifiques aux Sections du projet"""

    if 'Type accident' not in df.columns or df['Type accident'].isna().all():
        print("⚠️ Données insuffisantes")
        return

    def get_poi_info(position):
        for start, end in pois:
            start_km = int(np.floor(start / 1000))
            end_km = int(np.ceil(end / 1000))
            if start_km * 1000 <= position <= end_km * 1000:
                label = f"{start_km}–{end_km}" if start_km != end_km else f"{start_km}"
                return label, start_km
        return None, None

    df[['Sections du projet', 'section_km']] = (
        df['position_m'].apply(get_poi_info).apply(pd.Series)
    )

    df_pdi = df[df['Sections du projet'].notna() & df['Type accident'].notna()].copy()
    if df_pdi.empty:
        print("⚠️ Aucun accident dans les Sections du projet")
        return

    # ===============================
    # FIGURE 11 — Heatmap types × PDI
    # ===============================
    pivot_types = (
        df_pdi
        .pivot_table(
            index=['section_km', 'Sections du projet'],
            columns='Type accident',
            values='Num accident',
            aggfunc='count',
            fill_value=0
        )
        .sort_index(level='section_km')
    )

    top_types = df_pdi['Type accident'].value_counts().head(10).index
    pivot_types = pivot_types[top_types]
    pivot_types.index = pivot_types.index.droplevel(0)

    plt.figure(figsize=(16, max(12, len(pivot_types))))
    sns.heatmap(
        pivot_types,
        cmap="YlOrRd",
        annot=True,
        fmt='d',
        linewidths=0.5,
        linecolor='gray',
        cbar_kws={'label': "Nombre d'accidents"}
    )

    plt.title("Types d'accidents par Sections du projet", fontweight='bold')
    plt.xlabel("Type d'accident")
    plt.xticks(rotation=45, ha='right')
    plt.ylabel("Sections du projet (pk)")
    plt.tight_layout()
    plt.savefig(config.run_dir / "11_matrice_types_par_pdi.png", dpi=300)
    plt.close()

    
    # === FIGURE 12: Participant involvement across Sections du projets ===
    from collections import Counter
    
    # Extract participants per Sections du projet
    pdi_participants = {}
    for pdi_label in df_pdi['Sections du projet'].unique():
        pdi_subset = df_pdi[df_pdi['Sections du projet'] == pdi_label]
        participants = []
        
        for accident_type in pdi_subset['Type accident']:
            parts = accident_type.replace('-', ' ').split()
            participants.extend([p.strip().lower() for p in parts if len(p.strip()) > 2])
        
        pdi_participants[pdi_label] = Counter(participants)
    
    # Create stacked bar chart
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
    
    # Get all unique participants across all Sections du projets
    all_participants = set()
    for counts in pdi_participants.values():
        all_participants.update(counts.keys())
    
    # Map to clean names
    clean_participants = {}
    for p in all_participants:
        if p in participant_mapping:
            clean_name = participant_mapping[p]
            if clean_name not in clean_participants:
                clean_participants[clean_name] = p
    
    # Sort Sections du projets by km
    sorted_pdis = sorted(pdi_participants.keys(), 
                        key=lambda x: float(x.split('–')[0]))
    
    # Prepare data for stacked bar chart
    data_matrix = []
    for clean_name, orig_name in clean_participants.items():
        row = []
        for pdi in sorted_pdis:
            count = pdi_participants[pdi].get(orig_name, 0)
            row.append(count)
        data_matrix.append(row)
    
    # Plot stacked bar chart
    fig, ax = plt.subplots(figsize=(14, 7))
    
    colors_stack = [COLORS['segments'], COLORS['pdi_predefinis'], COLORS['pdi_etendus'], 
                   COLORS['pdi_crees'], '#8B4513', '#FF6B6B', '#FFD93D', '#95A5A6']
    
    x_pos = np.arange(len(sorted_pdis))
    bottom = np.zeros(len(sorted_pdis))
    
    for idx, (clean_name, row) in enumerate(zip(clean_participants.keys(), data_matrix)):
        color = colors_stack[idx % len(colors_stack)]
        ax.bar(x_pos, row, bottom=bottom, label=clean_name, 
              color=color, alpha=0.85, edgecolor='black', linewidth=0.5)
        bottom += np.array(row)
    
    ax.set_xticks(x_pos)
    ax.set_xticklabels(sorted_pdis, rotation=45, ha='right')
    ax.set_xlabel("Sections du projet (pk)", 
                 fontsize=12, fontweight='bold')
    ax.set_ylabel("Nombre d'implications dans les accidents", fontsize=12, fontweight='bold')
    ax.set_title(f"Répartition des participants aux accidents par Sections du projet\n"
                f"{config.road_name}, {config.governorate} — Période {config.start_year}–{config.end_year}",
                fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc='upper left', frameon=True, shadow=True, fontsize=10, ncol=2)
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    
    plt.tight_layout()
    plt.savefig(config.run_dir / "12_participants_par_pdi.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # === FIGURE 13: Temporal evolution of accident types in Sections du projets ===
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    # Get top 4 Sections du projets by accident count
    pdi_accident_counts = df_pdi['Sections du projet'].value_counts().head(4)
    
    for idx, (pdi_label, _) in enumerate(pdi_accident_counts.items()):
        if idx >= 4:
            break
            
        ax = axes[idx]
        pdi_subset = df_pdi[df_pdi['Sections du projet'] == pdi_label]
        
        # Get top 3 accident types for this Sections du projet
        top_types_pdi = pdi_subset['Type accident'].value_counts().head(3).index
        
        for acc_type in top_types_pdi:
            type_subset = pdi_subset[pdi_subset['Type accident'] == acc_type]
            yearly = type_subset.groupby('année').size()
            all_years = pd.Series(range(config.start_year, config.end_year + 1), name="année")
            yearly = yearly.reindex(all_years, fill_value=0)
            
            # Add icon
            t_lower = acc_type.lower()
            if 'moto' in t_lower and 'voiture' in t_lower:
                label = f"{acc_type[:20]}"
            elif 'pieton' in t_lower or 'piéton' in t_lower:
                label = f"{acc_type[:20]}"
            elif 'moto' in t_lower:
                label = f"{acc_type[:20]}"
            elif 'voiture' in t_lower:
                label = f"{acc_type[:20]}"
            else:
                label = acc_type[:20]
            
            ax.plot(yearly.index, yearly.values, marker='o', linewidth=2, 
                   markersize=6, label=label, alpha=0.8)
        
        ax.set_title(f"Sections du projet {pdi_label}", fontsize=11, fontweight='bold', pad=10)
        ax.set_xlabel("Année", fontsize=10, fontweight='bold')
        ax.set_ylabel("Nombre d'accidents", fontsize=10, fontweight='bold')
        ax.set_xticks(range(config.start_year, config.end_year + 1))
        ax.tick_params(axis='x', rotation=45, labelsize=8)
        ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax.legend(loc='best', frameon=True, fontsize=8)
        ax.grid(True, alpha=0.3, linestyle='--')
    
    # Hide unused subplots
    for idx in range(len(pdi_accident_counts), 4):
        axes[idx].set_visible(False)
    
    fig.suptitle(f"Évolution temporelle des types d'accidents dans les Sections du projet prioritaires\n"
                f"{config.road_name}, {config.governorate} — Période {config.start_year}–{config.end_year}",
                fontsize=14, fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(config.run_dir / "13_tendances_types_par_pdi.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # === FIGURE 14: Severity analysis by accident type in Sections du projets ===
    severity_data = []
    
    for acc_type in df_pdi['Type accident'].value_counts().head(10).index:
        type_subset = df_pdi[df_pdi['Type accident'] == acc_type]
        severity_data.append({
            'Type': acc_type,
            'Accidents': len(type_subset),
            'tues': type_subset['tues'].sum(),
            'blesses': type_subset['blesses'].sum(),
            'Gravité': (type_subset['tues'].sum() * 10 + type_subset['blesses'].sum()) / len(type_subset)
        })
    
    severity_df = pd.DataFrame(severity_data).sort_values('Gravité', ascending=True)
    
    # Add icons
    type_labels_severity = []
    for t in severity_df['Type']:
        t_lower = t.lower()
        if 'moto' in t_lower and 'voiture' in t_lower:
            icon = '🏍️🚗'
        elif 'pieton' in t_lower or 'piéton' in t_lower:
            icon = '🚶'
        elif 'moto' in t_lower:
            icon = '🏍️'
        elif 'voiture' in t_lower:
            icon = '🚗'
        elif 'camion' in t_lower:
            icon = '🚚'
        elif 'bus' in t_lower:
            icon = '🚌'
        else:
            icon = '•'
        type_labels_severity.append(f"{t}")
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    y_pos = np.arange(len(severity_df))
    colors_severity = plt.cm.Reds(severity_df['Gravité'] / severity_df['Gravité'].max())
    
    bars = ax.barh(y_pos, severity_df['Gravité'], color=colors_severity, 
                   alpha=0.85, edgecolor='black', linewidth=0.8)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(type_labels_severity, fontsize=10)
    ax.set_xlabel("Indice de gravité (pondéré : tués×10 + blessés)", fontsize=11, fontweight='bold')
    ax.set_title(f"Gravité des types d'accidents dans les Sections du projet\n"
                f"{config.road_name}, {config.governorate} — Période {config.start_year}–{config.end_year}",
                fontsize=14, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, axis='x', linestyle='--')
    
    # Add annotations
    for i, (bar, row) in enumerate(zip(bars, severity_df.itertuples())):
        ax.text(row.Gravité + 0.1, i, 
               f"{int(row.Accidents)} acc. | {int(row.tues)}M {int(row.blesses)}B",
               va='center', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(config.run_dir / "14_gravite_types_pdi.png", dpi=300, bbox_inches='tight')
    plt.close()
    
# ===============================
# Dataset Overview Report
# ===============================
def generate_dataset_report(df, config):
    """Génère un rapport visuel type 'Wrapped' du dataset"""
    
    # Calculate key statistics
    total_accidents = len(df)
    total_deaths = int(df['tues'].sum())
    total_injuries = int(df['blesses'].sum())
    date_range = f"{df['année'].min()}–{df['année'].max()}"
    
    # Deadliest year
    yearly_deaths = df.groupby('année')['tues'].sum()
    deadliest_year = yearly_deaths.idxmax()
    deadliest_year_count = int(yearly_deaths.max())
    
    # Most dangerous hour
    hourly_accidents = df.groupby('heure').size()
    dangerous_hour = int(hourly_accidents.idxmax())
    
    # Most common cause
    if 'causes' in df.columns and not df['causes'].isna().all():
        most_common_cause = df['causes'].value_counts().index[0]
        cause_count = df['causes'].value_counts().values[0]
    else:
        most_common_cause = "Non renseigné"
        cause_count = 0
    
    # Busiest month
    monthly_accidents = df.groupby('mois').size()
    busiest_month = monthly_accidents.idxmax()
    month_names = {1: 'Janvier', 2: 'Février', 3: 'Mars', 4: 'Avril', 
                   5: 'Mai', 6: 'Juin', 7: 'Juillet', 8: 'Août',
                   9: 'Septembre', 10: 'Octobre', 11: 'Novembre', 12: 'Décembre'}
    busiest_month_name = month_names.get(busiest_month, str(busiest_month))
    
    # Trend direction
    yearly_trend = df.groupby('année').size()
    trend_direction = "↗️ hausse" if yearly_trend.iloc[-1] > yearly_trend.iloc[0] else "↘️ baisse"
    trend_percent = abs(((yearly_trend.iloc[-1] - yearly_trend.iloc[0]) / yearly_trend.iloc[0]) * 100)
    
    # Create figure with cards layout
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # Color scheme
    bg_color = '#1a1a2e'
    card_color = '#16213e'
    accent_color = COLORS['pdi_predefinis']
    danger_color = COLORS['segments']
    text_color = 'white'
    
    fig.patch.set_facecolor(bg_color)
    
    # === CARD 1: Main Stats (large, top-left) ===
    ax1 = fig.add_subplot(gs[0:2, 0])
    ax1.set_facecolor(card_color)
    ax1.axis('off')
    
    ax1.text(0.5, 0.85, f"📊 {config.road_name}", ha='center', va='top',
            fontsize=32, fontweight='bold', color=accent_color)
    
    ax1.text(0.5, 0.70, f"{total_accidents:,}", ha='center', va='center',
            fontsize=56, fontweight='bold', color=text_color)
    ax1.text(0.5, 0.60, "accidents recensés", ha='center', va='top',
            fontsize=16, color=text_color, alpha=0.8)
    
    ax1.text(0.5, 0.45, date_range, ha='center', va='center',
            fontsize=20, color=text_color, alpha=0.9)
    ax1.text(0.5, 0.38, config.governorate, ha='center', va='center',
            fontsize=16, color=text_color, alpha=0.7)
    
    # Casualties box
    ax1.add_patch(plt.Rectangle((0.1, 0.05), 0.8, 0.25, 
                                facecolor=danger_color, alpha=0.2, 
                                edgecolor=danger_color, linewidth=2))
    ax1.text(0.3, 0.20, f"M {total_deaths}", ha='center', va='center',
            fontsize=24, fontweight='bold', color=danger_color)
    ax1.text(0.3, 0.12, "décès", ha='center', va='center',
            fontsize=12, color=text_color, alpha=0.8)
    
    ax1.text(0.7, 0.20, f"B {total_injuries}", ha='center', va='center',
            fontsize=24, fontweight='bold', color='#F4A261')
    ax1.text(0.7, 0.12, "blessés", ha='center', va='center',
            fontsize=12, color=text_color, alpha=0.8)
    
    # === CARD 2: Deadliest Year ===
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(card_color)
    ax2.axis('off')
    
    ax2.text(0.5, 0.80, "⚠️ Année la plus meurtrière", ha='center', va='top',
            fontsize=14, fontweight='bold', color=text_color, alpha=0.9)
    ax2.text(0.5, 0.50, str(deadliest_year), ha='center', va='center',
            fontsize=40, fontweight='bold', color=danger_color)
    ax2.text(0.5, 0.25, f"{deadliest_year_count} décès", ha='center', va='center',
            fontsize=16, color=text_color, alpha=0.8)
    
    # === CARD 3: Dangerous Hour ===
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor(card_color)
    ax3.axis('off')
    
    ax3.text(0.5, 0.80, "🕐 Heure la plus dangereuse", ha='center', va='top',
            fontsize=14, fontweight='bold', color=text_color, alpha=0.9)
    ax3.text(0.5, 0.45, f"{dangerous_hour}h", ha='center', va='center',
            fontsize=40, fontweight='bold', color=COLORS['pdi_crees'])
    
    # === CARD 4: Busiest Month ===
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor(card_color)
    ax4.axis('off')
    
    ax4.text(0.5, 0.80, "📅 Mois le plus accidentogène", ha='center', va='top',
            fontsize=14, fontweight='bold', color=text_color, alpha=0.9)
    ax4.text(0.5, 0.45, busiest_month_name, ha='center', va='center',
            fontsize=28, fontweight='bold', color=COLORS['pdi_etendus'])
    
    # === CARD 5: Trend ===
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.set_facecolor(card_color)
    ax5.axis('off')
    
    ax5.text(0.5, 0.80, "📈 Tendance", ha='center', va='top',
            fontsize=14, fontweight='bold', color=text_color, alpha=0.9)
    ax5.text(0.5, 0.50, trend_direction, ha='center', va='center',
            fontsize=28, fontweight='bold', 
            color=danger_color if "hausse" in trend_direction else COLORS['pdi_etendus'])
    ax5.text(0.5, 0.25, f"{trend_percent:.1f}%", ha='center', va='center',
            fontsize=20, color=text_color, alpha=0.8)
    
    # === CARD 6: Top Cause (large, bottom) ===
    ax6 = fig.add_subplot(gs[2, :])
    ax6.set_facecolor(card_color)
    ax6.axis('off')
    
    ax6.text(0.5, 0.75, "🎯 Cause principale", ha='center', va='top',
            fontsize=16, fontweight='bold', color=text_color, alpha=0.9)
    ax6.text(0.5, 0.45, most_common_cause, ha='center', va='center',
            fontsize=24, fontweight='bold', color=accent_color,
            wrap=True, bbox=dict(boxstyle='round,pad=0.5', 
                                facecolor=bg_color, edgecolor=accent_color, linewidth=2))
    if cause_count > 0:
        ax6.text(0.5, 0.15, f"{cause_count} accidents ({cause_count/total_accidents*100:.1f}%)", 
                ha='center', va='center',
                fontsize=14, color=text_color, alpha=0.7)
    
    # Overall title
    fig.text(0.5, 0.97, f"BILAN SÉCURITÉ ROUTIÈRE — {config.road_name}", 
            ha='center', va='top', fontsize=24, fontweight='bold', color=text_color)
    fig.text(0.5, 0.94, f"{config.governorate} • {config.start_year}–{config.end_year}", 
            ha='center', va='top', fontsize=14, color=text_color, alpha=0.7)
    
    plt.savefig(config.run_dir / "00_rapport_dataset.png", dpi=300, bbox_inches='tight',
               facecolor=bg_color)
    plt.close()
    
    # === DETAILED STATS VISUALIZATION ===
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.patch.set_facecolor('#f8f9fa')
    
    # Year-over-year accidents
    ax = axes[0, 0]
    yearly_counts = df.groupby('année').size()
    ax.fill_between(yearly_counts.index, yearly_counts.values, alpha=0.3, color=COLORS['pdi_predefinis'])
    ax.plot(yearly_counts.index, yearly_counts.values, marker='o', linewidth=3, 
           markersize=8, color=COLORS['pdi_predefinis'], markeredgecolor='white', markeredgewidth=2)
    ax.set_title("Évolution annuelle des accidents", fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel("Année", fontsize=11, fontweight='bold')
    ax.set_ylabel("Nombre d'accidents", fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    
    # Monthly distribution
    ax = axes[0, 1]
    monthly_counts = df.groupby('mois').size()
    colors_monthly = [COLORS['pdi_crees'] if i == busiest_month else COLORS['segments'] 
                     for i in monthly_counts.index]
    ax.bar(monthly_counts.index, monthly_counts.values, color=colors_monthly, 
          alpha=0.8, edgecolor='white', linewidth=2)
    ax.set_title("Distribution mensuelle", fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel("Mois", fontsize=11, fontweight='bold')
    ax.set_ylabel("Nombre d'accidents", fontsize=11, fontweight='bold')
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(['J', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D'])
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    
    # Hourly distribution
    ax = axes[1, 0]
    hourly_counts = df.groupby('heure').size().sort_index()
    colors_hourly = [COLORS['pdi_crees'] if i == dangerous_hour else COLORS['pdi_etendus'] 
                    for i in hourly_counts.index]
    ax.bar(hourly_counts.index, hourly_counts.values, color=colors_hourly, 
          alpha=0.8, edgecolor='white', linewidth=1)
    ax.set_title("Distribution horaire", fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel("Heure", fontsize=11, fontweight='bold')
    ax.set_ylabel("Nombre d'accidents", fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax.set_xticks(range(0, 24, 2))
    
    # Top causes
    ax = axes[1, 1]
    if 'causes' in df.columns and not df['causes'].isna().all():
        top_causes = df['causes'].value_counts().head(8)
        ax.barh(range(len(top_causes)), top_causes.values, 
               color=COLORS['segments'], alpha=0.8, edgecolor='white', linewidth=2)
        ax.set_yticks(range(len(top_causes)))
        ax.set_yticklabels([c[:30] + '...' if len(c) > 30 else c for c in top_causes.index], 
                          fontsize=9)
        ax.invert_yaxis()
        for i, v in enumerate(top_causes.values):
            ax.text(v + max(top_causes.values)*0.02, i, f'{int(v)}', 
                   va='center', fontsize=10, fontweight='bold')
    ax.set_title("Principales causes", fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel("Nombre d'accidents", fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x', linestyle='--')
    
    plt.suptitle(f"Analyse détaillée du dataset — {config.road_name}, {config.governorate}\n"
                f"Période {config.start_year}–{config.end_year}",
                fontsize=16, fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(config.run_dir / "00_analyse_detaillee_dataset.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # Print summary to console
    print(f"\n{'='*70}")
    print(f"📊 SYNTHÈSE DU DATASET")
    print(f"{'='*70}")
    print(f"Total accidents      : {total_accidents:,}")
    print(f"Période             : {date_range}")
    print(f"Décès               : {total_deaths:,}")
    print(f"blesses             : {total_injuries:,}")
    print(f"Année la plus meurtrière : {deadliest_year} ({deadliest_year_count} décès)")
    print(f"Heure la plus dangereuse : {dangerous_hour}h")
    print(f"Mois le plus accidentogène : {busiest_month_name}")
    print(f"Tendance            : {trend_direction} de {trend_percent:.1f}%")
    print(f"Cause principale    : {most_common_cause} ({cause_count} accidents)")
    print(f"{'='*70}\n")

# ===============================
# Main Pipeline
# ===============================
def run_analysis(config):
    """Exécution complète de l'analyse de sécurité routière"""
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams['font.family'] = 'DejaVu Sans'
    
    print(f"\n{'='*70}")
    print(f"ANALYSE DE SÉCURITÉ ROUTIÈRE — {config.road_name}")
    print(f"{'='*70}")
    print(f"Gouvernorat: {config.governorate}")
    print(f"Période: {config.start_year}–{config.end_year}")
    print(f"Répertoire de sortie: {config.run_dir}")
    print(f"Note: Sections du projet = Point d'Intérêt Dangereusement accidentogène")
    print(f"{'='*70}\n")
    
    # Load data
    df = load_and_filter_data(config)
    print(f"✓ Chargement: {len(df)} accidents recensés")
    
    # === Generate dataset report ===
    generate_dataset_report(df, config)
    print("  ✓ Figure 0: Rapport synthétique du dataset")
    
    # Analyze POIs
    poi_stats = analyze_pois(df, config.handpicked_pois)
    print(f"✓ Analyse: {len(poi_stats)} points d'intérêt dangereusement accidentogènes (Sections du projet) évalués")
    
    # Generate all plots
    print("\n📊 Génération des visualisations...")
    plot_kde_density(df, config)
    print("  ✓ Figure 1: Densité KDE")
    
    plot_histogram(df, config)
    print("  ✓ Figure 2: Distribution spatiale")
    
    plot_poi_accidents(poi_stats, config)
    print("  ✓ Figure 3: Accidents par Sections du projet")
    
    # Process with two different thresholds
    results = {}
    for min_acc in [1, 2]:
        print(f"\n  📍 Traitement avec seuil minimum: {min_acc} accident(s)")
        
        # Detect segments with threshold
        top_segments = detect_top_segments(df, config.bin_size_m, min_accidents=min_acc)
        top_segments_filtered = filter_segments_excluding_pois(top_segments, config.handpicked_pois)
        print(f"    ✓ {len(top_segments_filtered)} segments détectés (seuil ≥ {min_acc})")
        
        # Comparison plot (only once for threshold=1)
        # plot_segments_vs_pois(top_segments_filtered, poi_stats, config, min_acc)
        # print("  ✓ Figure 4: Comparaison segments/Sections du projet")
        
        # Basic combined view
        combined_basic = unify_data(top_segments_filtered, config.handpicked_pois, df)
        plot_combined_basic(combined_basic, config, min_acc)
        print(f"    ✓ Figure 5{'a' if min_acc == 1 else 'b'}: Vue consolidée (seuil {min_acc})")
        
        # Extended analysis
        combined_extended = extend_pois(combined_basic.copy())
        combined_final = create_pois_from_consecutive(combined_extended)
        
        overlap = check_overlaps(combined_final)
        if overlap:
            print(f"    ⚠️ ATTENTION (seuil {min_acc}): {overlap}")
        else:
            print(f"    ✓ Validation (seuil {min_acc}): Aucun chevauchement")
        
        plot_combined_extended(combined_final, config, min_acc)
        print(f"    ✓ Figure 6{'a' if min_acc == 1 else 'b'}: Analyse approfondie (seuil {min_acc})")
        
        results[min_acc] = {
            'segments': top_segments_filtered,
            'combined': combined_final
        }
    
    # Yearly trends (once)
    print(f"\n  📈 Génération des tendances temporelles...")
    plot_yearly_trends(df, config.handpicked_pois, config)
    print(f"  ✓ Figures 7-{6+len(config.handpicked_pois)}: Tendances temporelles par Sections du projet")
    
    # Causes heatmap (once)
    plot_causes_heatmap(df, config.handpicked_pois, config)
    print("  ✓ Figure 8: Matrice de causalité par Sections du projet")
    
    plot_accident_types_analysis(df, config)
    print("  ✓ Figure 9: Analyse des types d'accidents")
    print("  ✓ Figure 10: Tendance temporelle des types")
    
    plot_pdi_accident_types_analysis(df, config.handpicked_pois, config)
    print("  ✓ Figure 11: Matrice des types par Sections du projet")
    print("  ✓ Figure 12: Participants par Sections du projet")
    print("  ✓ Figure 13: Tendances par Sections du projet prioritaires")
    print("  ✓ Figure 14: Gravité par type dans Sections du projet")
    
    # Save summary tables
    poi_stats.to_csv(config.run_dir / "tableau_pdi_statistiques.csv", index=False, encoding='utf-8-sig')
    results[1]['combined'].to_csv(config.run_dir / "tableau_zones_accidentogenes_seuil1.csv", 
                                   index=False, encoding='utf-8-sig')
    results[2]['combined'].to_csv(config.run_dir / "tableau_zones_accidentogenes_seuil2.csv", 
                                   index=False, encoding='utf-8-sig')
    
    print(f"\n{'='*70}")
    print(f"✓ ANALYSE TERMINÉE")
    print(f"📁 Résultats disponibles dans: {config.run_dir}")
    print(f"📊 Graphiques générés: {14 + len(config.handpicked_pois)}")  
    print(f"📋 Tableaux CSV: 3 fichiers")
    print(f"{'='*70}\n")
    
    return df, results, poi_stats

# ===============================
# Example Usage
# ===============================
if __name__ == "__main__":
    import sys
    from road_configs import CONFIG_RN7_BIZERTE, CONFIG_RN8_BIZERTE, CONFIG_RN11_BIZERTE
    
    # Map route flags to configs
    CONFIGS = {
        'rn7': CONFIG_RN7_BIZERTE,
        'rn8': CONFIG_RN8_BIZERTE,
        'rn11': CONFIG_RN11_BIZERTE
    }
    
    # Get route from command line argument or use default
    route = sys.argv[1].lower() if len(sys.argv) > 1 else 'all'
    
    if route != 'all' and route not in CONFIGS:
        print(f"Route '{route}' non reconnue. Options: {list(CONFIGS.keys())}")
        sys.exit(1)
    
    print(f"📍 Analyse de la route: {route.upper()}")
    
    
    if route =='all':
        print("running all routes")
        for configuration in CONFIGS.keys():
            config = Config(**CONFIGS[configuration])
            df, results, poi_stats = run_analysis(config)
    else:
        print(f"running route {route}")
        # Run analysis
        config = Config(**CONFIGS[route])
        df, results, poi_stats = run_analysis(config)