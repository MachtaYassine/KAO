"""
Configurations des routes pour l'analyse de sécurité routière
"""
START_YEAR = 2015
END_YEAR = 2025
BIN_SIZE_M = 1000
KDE_BANDWIDTH = 1500
OUTPUT_DIR = "resultats_analyse_securite_routiere"

# RN7 – Bizerte
CONFIG_RN7_BIZERTE = {
    'json_path': "N7.json",
    'road_pattern': r"Nationale\s*7",
    'governorate': "Bizerte",
    'road_name': "RN7",
    'start_year': START_YEAR,
    'end_year': END_YEAR,
    'bin_size_m': BIN_SIZE_M,
    'kde_bandwidth': KDE_BANDWIDTH,
    'handpicked_pois': [
        (33195, 33195),
        (42550, 42550),
        (50236, 50236),
        (66000, 69000),
        (90000, 91000),
        (95000, 95000),
        (108000, 108000),
        (121000, 121000),
    ],
    'output_dir': OUTPUT_DIR
}


# RN8 – Bizerte
CONFIG_RN8_BIZERTE = {
    'json_path': "N8.json",
    'road_pattern': r"Nationale\s*8",
    'governorate': "Bizerte",
    'road_name': "RN8",
    'start_year': START_YEAR,
    'end_year': END_YEAR,
    'bin_size_m': BIN_SIZE_M,
    'kde_bandwidth': KDE_BANDWIDTH,
    'handpicked_pois': [
        (32000, 33000),
        (35000, 37000),
        (47630, 47630),
        (61700, 61700),
    ],
    'output_dir': OUTPUT_DIR
}

# RN8 – Bizerte (sous demande de dim)
CONFIG_RN8_BIZERTE_2 = {
    'json_path': "N8.json",
    'road_pattern': r"Nationale\s*8",
    'governorate': "Bizerte",
    'road_name': "RN8_2",
    'start_year': START_YEAR,
    'end_year': END_YEAR,
    'bin_size_m': BIN_SIZE_M,
    'kde_bandwidth': KDE_BANDWIDTH,
    'handpicked_pois': [
        (29000, 31500),
        (32000, 33800),
        (34000, 36800),
        (37000, 39000),
    ],
    'output_dir': OUTPUT_DIR
}

# RN11 – Bizerte
CONFIG_RN11_BIZERTE = {
    'json_path': "N11.json",
    'road_pattern': r"Nationale\s*11",
    'governorate': "Bizerte",
    'road_name': "RN11",
    'start_year': START_YEAR,
    'end_year': END_YEAR,
    'bin_size_m': BIN_SIZE_M,
    'kde_bandwidth': KDE_BANDWIDTH,
    'handpicked_pois': [
        (3000, 5000),
        (7000, 9000),
        (15000, 15000),
        (34000, 34000),
    ],
    'output_dir': OUTPUT_DIR
}


# RR69
CONFIG_RR69 = {
    'json_path': "R69.json",
    'road_pattern': r"Régionale\s*69",
    'governorate': "Bizerte",
    'road_name': "RR69",
    'start_year': START_YEAR,
    'end_year': END_YEAR,
    'bin_size_m': BIN_SIZE_M,
    'kde_bandwidth': KDE_BANDWIDTH,
    'handpicked_pois': [
        (0, 1000),        # Croisement RN7
        (27000, 29000),
        (32000, 35000),
    ],
    'output_dir': OUTPUT_DIR
}


# RR50
CONFIG_RR50 = {
    'json_path': "R50.json",
    'road_pattern': r"Régionale\s*50",
    'governorate': "Bizerte",
    'road_name': "RR50",
    'start_year': START_YEAR,
    'end_year': END_YEAR,
    'bin_size_m': BIN_SIZE_M,
    'kde_bandwidth': KDE_BANDWIDTH,
    'handpicked_pois': [
        (52000, 52000),
    ],
    'output_dir': OUTPUT_DIR
}


# RR151
CONFIG_RR151 = {
    'json_path': "R151.json",
    'road_pattern': r"Régionale\s*151",
    'governorate': "Bizerte",
    'road_name': "RR151",
    'start_year': START_YEAR,
    'end_year': END_YEAR,
    'bin_size_m': BIN_SIZE_M,
    'kde_bandwidth': KDE_BANDWIDTH,
    'handpicked_pois': [
        (16000, 16000),
        (20000, 20000),
        (24000, 24000),
    ],
    'output_dir': OUTPUT_DIR
}


# RR57 (origine à vérifier)
CONFIG_RR57 = {
    'json_path': "R57.json",
    'road_pattern': r"Régionale\s*57",
    'governorate': "Bizerte",
    'road_name': "RR57",
    'start_year': START_YEAR,
    'end_year': END_YEAR,
    'bin_size_m': BIN_SIZE_M,
    'kde_bandwidth': KDE_BANDWIDTH,
    'handpicked_pois': [
        (3000, 5000),
    ],
    'output_dir': OUTPUT_DIR
}



# RR70
CONFIG_RR70 = {
    'json_path': "R70.json",
    'road_pattern': r"Régionale\s*70",
    'governorate': "Bizerte",
    'road_name': "RR70",
    'start_year': START_YEAR,
    'end_year': END_YEAR,
    'bin_size_m': BIN_SIZE_M,
    'kde_bandwidth': KDE_BANDWIDTH,
    'handpicked_pois': [
        (5000, 6000),
    ],
    'output_dir': OUTPUT_DIR
}


CONFIG_RL314 = {
    'json_path': "L314.json",
    'road_pattern': r"Locale\s*314",
    'governorate': "Bizerte",
    'road_name': "RL314",
    'start_year': START_YEAR,
    'end_year': END_YEAR,
    'bin_size_m': BIN_SIZE_M,
    'kde_bandwidth': KDE_BANDWIDTH,
    'handpicked_pois': [
        (2000, 4000),
    ],
    'output_dir': OUTPUT_DIR
}


CONFIG_RL337 = {
    'json_path': "L337.json",
    'road_pattern': r"Locale\s*337",
    'governorate': "Bizerte",
    'road_name': "RL337",
    'start_year': START_YEAR,
    'end_year': END_YEAR,
    'bin_size_m': BIN_SIZE_M,
    'kde_bandwidth': KDE_BANDWIDTH,
    'handpicked_pois': [
        (6000, 9000),
    ],
    'output_dir': OUTPUT_DIR
}


CONFIG_RL437 = {
    'json_path': "L437.json",
    'road_pattern': r"Locale\s*437",
    'governorate': "Bizerte",
    'road_name': "RL437",
    'start_year': START_YEAR,
    'end_year': END_YEAR,
    'bin_size_m': BIN_SIZE_M,
    'kde_bandwidth': KDE_BANDWIDTH,
    'handpicked_pois': [
        (6000, 7000),
    ],
    'output_dir': OUTPUT_DIR
}


ALL_ROAD_CONFIGS = {
    # National roads
    "rn7": CONFIG_RN7_BIZERTE,
    "rn8": CONFIG_RN8_BIZERTE,
    "rn8_2" : CONFIG_RN8_BIZERTE_2,
    "rn11": CONFIG_RN11_BIZERTE,

    # Regional roads
    "r69": CONFIG_RR69,
    "r50": CONFIG_RR50,
    "r151": CONFIG_RR151,
    "r57": CONFIG_RR57,
    "r70": CONFIG_RR70,

    # Local roads
    "l314": CONFIG_RL314,
    "l337": CONFIG_RL337,
    "l437": CONFIG_RL437,
}
