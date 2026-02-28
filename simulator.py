import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation
from matplotlib.lines import Line2D
import random
import os

# ============================================================================
# SECTION 1: PHYSICAL CONSTANTS & CONFIGURATION
# ============================================================================
RHO = 1025          # Seawater density (kg/m³)
G = 9.81            # Gravitational acceleration (m/s²)
REFERENCE_PRESSURE = 1e-6  # Reference pressure for dB (1 µPa)

# Grid Configuration
GRID_SIZE = 5
SPACING = 1000      # meters between sensors
SENSING_RANGE = 950 # meters (hydrophone detection radius)
SENSOR_DEPTH = 50   # meters (depth of deployed hydrophones)

# Get the directory where this script is located (ensures files save in demo-4 folder)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FILE_NAME = os.path.join(SCRIPT_DIR, "testing.csv")          # Sensor features only (for ML input)
FILE_ACTUAL = os.path.join(SCRIPT_DIR, "actual_values.csv")   # Ground truth only (for comparison)
FLEET_SIZE = random.randint(6, 10)  # Randomly choose 4-6 ships per simulation
SAFE_DISTANCE = 450

sensors = [(i * SPACING, j * SPACING, SENSOR_DEPTH) for i in range(GRID_SIZE) for j in range(GRID_SIZE)]

# ============================================================================
# SECTION 2: REALISTIC VEHICLE PROFILES
# ============================================================================
# Based on real maritime acoustic research data
# SL ranges from Arveson & Vendittis (2000), Ross (1976)
# Frequencies based on propeller blade rates and machinery

VEHICLE_TYPES = {
    'Cargo Ship': {
        'weight': (80000, 200000),      # Displacement in kg
        'speed': (5, 12),               # Knots
        'freq_hz': (30, 60),            # Dominant frequency - LOW (more distinct)
        'sl_base': (180, 195),          # Source Level - LOUDEST
        'propeller_diameter': (5.0, 8.0),  # meters
        'num_blades': (4, 6),
        'draft': (8, 14),               # meters (vessel depth below waterline)
        'color': 'orange', 'marker': 's'
    },
    'Cruiser': {
        'weight': (30000, 80000),
        'speed': (8, 18),
        'freq_hz': (200, 350),          # Distinct mid-range frequency
        'sl_base': (160, 175),          # Medium-loud
        'propeller_diameter': (2.5, 4.0),
        'num_blades': (3, 5),
        'draft': (4, 8),
        'color': 'green', 'marker': 'P'
    },
    'Speedboat': {
        'weight': (1000, 10000),
        'speed': (20, 45),
        'freq_hz': (1000, 2500),        # HIGH frequency - very distinct
        'sl_base': (145, 165),          # Lower source level
        'propeller_diameter': (0.3, 0.8),
        'num_blades': (2, 4),
        'draft': (0.5, 2),
        'color': 'blue', 'marker': '>'
    },
    'Submarine': {
        'weight': (20000, 80000),
        'speed': (4, 15),
        'freq_hz': (5, 25),             # VERY LOW frequency - stealth
        'sl_base': (110, 135),          # QUIETEST - stealth design
        'propeller_diameter': (3.0, 6.0),
        'num_blades': (5, 7),           # More blades = smoother, quieter
        'depth': (30, 150),             # Operating depth in meters
        'color': 'yellow', 'marker': 'd'
    }
}

# ============================================================================
# SECTION 3: PHYSICS ENGINE - Real Underwater Acoustics
# ============================================================================

def calculate_sound_speed(T, S, D):
    """
    Mackenzie's Equation (1981) for speed of sound in seawater.
    Valid for: 0°C < T < 35°C, 0 < S < 45 ppt, 0 < D < 8000m
    
    Args:
        T: Temperature in °C
        S: Salinity in ppt (parts per thousand)
        D: Depth in meters
    
    Returns:
        Speed of sound in m/s
    """
    c = (1448.96 + 4.591*T - 5.304e-2*T**2 + 2.374e-4*T**3
         + 1.340*(S - 35) + 1.630e-2*D + 1.675e-7*D**2
         - 1.025e-2*T*(S - 35) - 7.139e-13*T*D**3)
    return c

def calculate_thorp_absorption(f_hz):
    """
    Thorp's Formula for frequency-dependent absorption coefficient.
    Returns absorption in dB/km.
    
    Based on: Thorp, W. H. (1967). Analytic Description of the Low-Frequency 
    Attenuation Coefficient. JASA.
    
    Args:
        f_hz: Frequency in Hz
    
    Returns:
        Absorption coefficient in dB/km
    """
    f_khz = f_hz / 1000.0
    
    # Full Thorp formula
    alpha = (0.11 * f_khz**2 / (1 + f_khz**2) +   # Boric acid relaxation
             44 * f_khz**2 / (4100 + f_khz**2) +   # Magnesium sulfate relaxation
             2.75e-4 * f_khz**2 +                   # Pure water viscosity
             0.003)                                  # Scattering
    return alpha

def calculate_transmission_loss(range_m, f_hz):
    """
    Calculate total Transmission Loss (TL) in dB.
    TL = Spreading Loss + Absorption Loss
    
    Uses spherical spreading (deep water assumption).
    
    Args:
        range_m: Distance in meters
        f_hz: Frequency in Hz
    
    Returns:
        Transmission Loss in dB
    """
    if range_m < 1:
        range_m = 1  # Avoid log(0)
    
    # Spherical spreading loss
    spreading_loss = 20 * np.log10(range_m)
    
    # Absorption loss
    alpha = calculate_thorp_absorption(f_hz)  # dB/km
    absorption_loss = alpha * (range_m / 1000.0)
    
    return spreading_loss + absorption_loss

def calculate_source_level(speed_knots, weight_kg, base_sl, propeller_diameter):
    """
    Calculate dynamic Source Level based on Ross (1976) propeller noise model.
    
    SL scales with speed^6 (cavitation) and propeller diameter^2.
    We use a simplified version normalized to the base_sl.
    
    Args:
        speed_knots: Current speed in knots
        weight_kg: Vessel displacement
        base_sl: Baseline source level at reference conditions
        propeller_diameter: Propeller diameter in meters
    
    Returns:
        Dynamic source level in dB re 1µPa @ 1m
    """
    # Reference speed for the base SL (assumed 10 knots)
    ref_speed = 10.0
    
    # Speed factor: SL increases ~60*log10(V/Vref) 
    # (Ross suggests 50-60, we use 55)
    if speed_knots < 1:
        speed_knots = 1
    speed_factor = 55 * np.log10(speed_knots / ref_speed)
    
    # Propeller diameter contribution (larger = louder)
    # Normalized to 3m reference diameter
    diameter_factor = 20 * np.log10(propeller_diameter / 3.0)
    
    # Random machinery noise fluctuation (engine variations, sea state)
    noise_fluctuation = random.gauss(0, 2)
    
    return base_sl + speed_factor + diameter_factor + noise_fluctuation

def calculate_doppler_shift(f_source, v_radial, sound_speed):
    """
    Calculate Doppler frequency shift for a moving source.
    
    Args:
        f_source: Source frequency in Hz
        v_radial: Radial velocity component (positive = approaching) in m/s
        sound_speed: Local speed of sound in m/s
    
    Returns:
        Observed frequency in Hz
    """
    # Avoid division by zero or negative denominator
    denominator = sound_speed - v_radial
    if denominator <= 0:
        denominator = 1
    
    f_observed = f_source * (sound_speed / denominator)
    return f_observed

def calculate_ambient_noise(sea_state, wind_speed_knots, shipping_density):
    """
    Calculate ambient noise level using Wenz curves approximation.
    
    Based on: Wenz, G. M. (1962). Acoustic Ambient Noise in the Ocean.
    
    Args:
        sea_state: Sea state (0-9 Beaufort scale)
        wind_speed_knots: Wind speed in knots
        shipping_density: Traffic density factor (0-1)
    
    Returns:
        Ambient noise level in dB re 1µPa
    """
    # Wind/wave noise (dominant 100Hz - 10kHz)
    # NL ≈ 44 + 20*log10(V_wind) for wind-driven noise
    if wind_speed_knots < 1:
        wind_speed_knots = 1
    wind_noise = 44 + 20 * np.log10(wind_speed_knots)
    
    # Shipping noise contribution (dominant 10-1000 Hz)
    shipping_noise = 50 + 10 * shipping_density + random.uniform(-3, 3)
    
    # Biological noise (random clicks, whale calls, etc.)
    bio_noise = random.uniform(35, 45)
    
    # Total ambient noise (incoherent addition)
    # NL_total = 10*log10(10^(NL1/10) + 10^(NL2/10) + ...)
    total = 10 * np.log10(10**(wind_noise/10) + 
                          10**(shipping_noise/10) + 
                          10**(bio_noise/10))
    return total

def calculate_snr(received_level, noise_level):
    """
    Calculate Signal-to-Noise Ratio.
    
    Args:
        received_level: Received signal level in dB
        noise_level: Ambient noise level in dB
    
    Returns:
        SNR in dB
    """
    return received_level - noise_level

# ============================================================================
# SECTION 4: VESSEL GENERATION
# ============================================================================
ship_counter = 1

def get_new_vessel():
    global ship_counter
    v_type = random.choice(list(VEHICLE_TYPES.keys()))
    p = VEHICLE_TYPES[v_type]
    
    # Spawn from random edge
    edge = random.choice(['L', 'R', 'B', 'T'])
    if edge == 'L': 
        start = np.array([-1200.0, random.uniform(0, 4000)])
        angle = random.uniform(-15, 15)  # Heading right
    elif edge == 'R': 
        start = np.array([5200.0, random.uniform(0, 4000)])
        angle = random.uniform(165, 195)  # Heading left
    elif edge == 'B': 
        start = np.array([random.uniform(0, 4000), -1200.0])
        angle = random.uniform(75, 105)  # Heading up
    else: 
        start = np.array([random.uniform(0, 4000), 5200.0])
        angle = random.uniform(255, 285)  # Heading down
    
    # Randomize all physical properties within realistic ranges
    speed_knots = random.uniform(*p['speed'])
    weight = random.uniform(*p['weight'])
    base_freq = random.uniform(*p['freq_hz'])
    base_sl = random.uniform(*p['sl_base'])
    prop_diameter = random.uniform(*p['propeller_diameter'])
    num_blades = random.randint(*p['num_blades'])
    
    # Depth handling
    if v_type == 'Submarine':
        vessel_depth = random.uniform(*p['depth'])
    else:
        vessel_depth = random.uniform(*p['draft']) / 2  # Half draft for surface vessels
    
    vessel = {
        "id": ship_counter,
        "type": v_type,
        "pos": start.astype(float),
        "depth": vessel_depth,
        "speed_knots": speed_knots,
        "speed_mps": speed_knots * 0.51444,  # Convert to m/s
        "angle": float(angle),
        "weight": weight,
        "base_freq": base_freq,
        "base_sl": base_sl,
        "propeller_diameter": prop_diameter,
        "num_blades": num_blades,
        "path_x": [], "path_y": [],
        "time_in_sim": 0
    }
    ship_counter += 1
    return vessel

# ============================================================================
# SECTION 5: VISUALIZATION SETUP
# ============================================================================
active_fleet = [get_new_vessel() for _ in range(FLEET_SIZE)]

fig, ax = plt.subplots(figsize=(12, 12))
ax.set_facecolor('#f0f8ff')  # Light ocean blue

sensor_dots = []
for i, (sx, sy, sz) in enumerate(sensors):
    ax.add_patch(patches.Circle((sx, sy), SENSING_RANGE, color='blue', alpha=0.05))
    ax.text(sx-120, sy+120, f"S{i+1}", color='darkblue', fontsize=7, fontweight='bold')
    p, = ax.plot(sx, sy, 'o', color='#004488', markersize=5)
    sensor_dots.append(p)

MAX_FLEET = 10  # Maximum possible fleet size for visualization
vessel_markers = [ax.plot([], [], 'o', markersize=14)[0] for _ in range(MAX_FLEET)]
vessel_texts = [ax.text(0, 0, '', color='black', fontsize=8, fontweight='bold') for _ in range(MAX_FLEET)]
vessel_paths = [ax.plot([], [], '-', linewidth=1.5, alpha=0.5)[0] for _ in range(MAX_FLEET)]

sim_clock = 0

# ============================================================================
# SECTION 6: MAIN SIMULATION LOOP
# ============================================================================
def update(frame):
    global active_fleet, sim_clock
    sim_clock += 1
    sensor_data_buffer = []   # For testing.csv (features only)
    actual_data_buffer = []   # For actual_values.csv (ground truth)
    
    # Dynamic Environmental Conditions (slowly varying)
    base_temp = 15.0 + 3 * np.sin(sim_clock / 500)  # Seasonal variation
    base_salinity = 35.0 + 0.5 * np.sin(sim_clock / 300)
    sea_state = random.randint(2, 5)
    wind_speed = random.uniform(5, 20)
    shipping_density = random.uniform(0.2, 0.6)
    
    sensor_active = [False] * len(sensors)
    
    for idx, v in enumerate(active_fleet):
        # ---- A. COLLISION AVOIDANCE ----
        repulsion = np.array([0.0, 0.0])
        for other in active_fleet:
            if v['id'] != other['id']:
                d = np.linalg.norm(v['pos'] - other['pos'])
                if d < SAFE_DISTANCE:
                    diff = v['pos'] - other['pos']
                    repulsion += (diff / (d + 1)) * 3.0
        
        # ---- B. MOVEMENT ----
        v['time_in_sim'] += 1
        rad = np.radians(v['angle'])
        v['pos'] += (np.array([np.cos(rad), np.sin(rad)]) * v['speed_mps'] + repulsion)
        v['path_x'].append(v['pos'][0])
        v['path_y'].append(v['pos'][1])
        
        # ---- C. PHYSICS-BASED DATA EXTRACTION ----
        for i, (sx, sy, sz) in enumerate(sensors):
            # 3D distance calculation
            dx = v['pos'][0] - sx
            dy = v['pos'][1] - sy
            dz = v['depth'] - sz
            range_3d = np.sqrt(dx**2 + dy**2 + dz**2)
            range_2d = np.sqrt(dx**2 + dy**2)
            
            if range_2d < SENSING_RANGE:
                sensor_active[i] = True
                
                # Local environmental conditions (add spatial variance)
                local_temp = base_temp + random.uniform(-0.5, 0.5)
                local_salinity = base_salinity + random.uniform(-0.2, 0.2)
                local_depth = sz + random.uniform(-5, 5)
                
                # 1. Calculate local sound speed
                sound_speed = calculate_sound_speed(local_temp, local_salinity, local_depth)
                
                # 2. Calculate dynamic source level
                source_level = calculate_source_level(
                    v['speed_knots'], v['weight'], v['base_sl'], v['propeller_diameter']
                )
                
                # 3. Calculate transmission loss
                transmission_loss = calculate_transmission_loss(range_3d, v['base_freq'])
                
                # 4. Calculate received level (Passive Sonar Equation)
                received_level = source_level - transmission_loss
                
                # 5. Calculate ambient noise
                ambient_noise = calculate_ambient_noise(sea_state, wind_speed, shipping_density)
                
                # 6. Calculate SNR
                snr = calculate_snr(received_level, ambient_noise)
                
                # 7. Calculate Doppler shift
                # Radial velocity: component of velocity towards sensor
                if range_2d > 0:
                    v_radial = -v['speed_mps'] * (dx * np.cos(rad) + dy * np.sin(rad)) / range_2d
                else:
                    v_radial = 0
                freq_observed = calculate_doppler_shift(v['base_freq'], v_radial, sound_speed)
                
                # 8. Detection threshold (typical: SNR > 5-10 dB for detection)
                detection_threshold = 6  # dB
                is_detected = snr > detection_threshold
                
                # 9. Time of arrival (for localization)
                time_of_arrival = range_3d / sound_speed
                
                # 10. Bearing angle from sensor to vessel
                bearing = np.degrees(np.arctan2(dy, dx)) % 360
                
                # ================================================================
                # 11. ADD 20% NOISE (realistic but minimal for good ML accuracy)
                # ================================================================
                doppler_shift_true = freq_observed - v['base_freq']
                
                # Apply 20% of original noise to all measurements
                received_level_noisy = received_level + random.gauss(0, 0.9) + random.uniform(-0.4, 0.4)
                source_level_noisy = source_level + random.gauss(0, 1.2) + random.uniform(-0.6, 0.6)
                transmission_loss_noisy = transmission_loss + random.gauss(0, 0.6) + random.uniform(-0.3, 0.3)
                freq_noise_factor = 1 + random.gauss(0, 0.016) + random.uniform(-0.006, 0.006)
                freq_observed_noisy = freq_observed * freq_noise_factor
                doppler_shift_noisy = doppler_shift_true + random.gauss(0, abs(doppler_shift_true) * 0.03 + 0.4)
                snr_noisy = snr + random.gauss(0, 0.7) + random.uniform(-0.3, 0.3)
                bearing_noisy = (bearing + random.gauss(0, 1.6) + random.uniform(-0.8, 0.8)) % 360
                toa_noise_factor = 1 + random.gauss(0, 0.012) + random.uniform(-0.004, 0.004)
                time_of_arrival_noisy = time_of_arrival * toa_noise_factor
                sound_speed_noisy = sound_speed + random.gauss(0, 1.6) + random.uniform(-0.6, 0.6)
                local_temp_noisy = local_temp + random.gauss(0, 0.16)
                local_salinity_noisy = local_salinity + random.gauss(0, 0.08)
                
                # Separate data into two buffers
                # 1. Sensor Features (for ML input - testing.csv) - WITH 20% NOISE
                sensor_data_buffer.append({
                    "Timestamp": sim_clock,
                    "Ship_ID": v['id'],
                    "Sensor_ID": i + 1,
                    
                    # Acoustic Features (what sensors measure)
                    "Received_Level_dB": round(received_level_noisy, 2),
                    "Source_Level_dB": round(source_level_noisy, 2),
                    "Transmission_Loss_dB": round(transmission_loss_noisy, 2),
                    "Frequency_Hz": round(freq_observed_noisy, 2),
                    "Doppler_Shift_Hz": round(doppler_shift_noisy, 2),
                    "SNR_dB": round(snr_noisy, 2),
                    "Ambient_Noise_dB": round(ambient_noise + random.gauss(0, 0.4), 2),
                    "Is_Detected": is_detected,
                    
                    # Propagation Features
                    "Sound_Speed_mps": round(sound_speed_noisy, 2),
                    "Time_of_Arrival_s": round(time_of_arrival_noisy, 6),
                    "Bearing_deg": round(bearing_noisy, 2),
                    
                    # Environmental Context
                    "Water_Temp_C": round(local_temp_noisy, 2),
                    "Salinity_ppt": round(local_salinity_noisy, 2),
                    "Sensor_Depth_m": round(local_depth + random.gauss(0, 0.3), 1),
                    "Sea_State": sea_state,
                    "Wind_Speed_knots": round(wind_speed + random.gauss(0, 0.3), 1)
                })
                
                # 2. Ground Truth (for comparison - actual_values.csv)
                actual_data_buffer.append({
                    "Timestamp": sim_clock,
                    "Ship_ID": v['id'],
                    "Sensor_ID": i + 1,
                    "Actual_Type": v['type'],
                    "Actual_Weight_kg": int(v['weight']),
                    "Actual_Speed_knots": round(v['speed_knots'], 2),
                    "Actual_Direction_deg": round(v['angle'] % 360, 2),
                    "Actual_Depth_m": round(v['depth'], 1),
                    "Actual_Range_m": round(range_3d, 1)
                })
        
        # ---- D. VISUALIZATION UPDATE ----
        p_config = VEHICLE_TYPES[v['type']]
        vessel_markers[idx].set_data([v['pos'][0]], [v['pos'][1]])
        vessel_markers[idx].set_marker(p_config['marker'])
        vessel_markers[idx].set_color(p_config['color'])
        vessel_texts[idx].set_text(f"ID:{v['id']}\n{v['speed_knots']:.0f}kn")
        vessel_texts[idx].set_position((v['pos'][0] + 80, v['pos'][1] + 80))
        
        vessel_paths[idx].set_data(v['path_x'], v['path_y'])
        vessel_paths[idx].set_color(p_config['color'])
        
        # Respawn if out of bounds
        if not (-1600 < v['pos'][0] < 5600 and -1600 < v['pos'][1] < 5600):
            active_fleet[idx] = get_new_vessel()
    
    # Clear unused vessel markers (when fleet size < MAX_FLEET)
    for idx in range(len(active_fleet), MAX_FLEET):
        vessel_markers[idx].set_data([], [])
        vessel_texts[idx].set_text('')
        vessel_paths[idx].set_data([], [])
    
    # Update sensor colors
    for i, active in enumerate(sensor_active):
        sensor_dots[i].set_color('#00ff88' if active else '#004488')
        sensor_dots[i].set_markersize(7 if active else 5)
    
    # Save data to separate files
    if sensor_data_buffer:
        pd.DataFrame(sensor_data_buffer).to_csv(FILE_NAME, mode='a', header=not os.path.exists(FILE_NAME), index=False)
        pd.DataFrame(actual_data_buffer).to_csv(FILE_ACTUAL, mode='a', header=not os.path.exists(FILE_ACTUAL), index=False)
    
    return vessel_markers + vessel_texts + vessel_paths + sensor_dots

# ============================================================================
# SECTION 7: RUN SIMULATION
# ============================================================================
ani = FuncAnimation(fig, update, frames=5000, interval=40, blit=False)

ax.set_xlim(-1200, 5200)
ax.set_ylim(-1200, 5200)
ax.set_xlabel('X Position (meters)', fontsize=12, fontweight='bold')
ax.set_ylabel('Y Position (meters)', fontsize=12, fontweight='bold')
ax.set_title('Under Water Sensor Networking Simulation', 
             fontsize=14, fontweight='bold', pad=15)
ax.grid(True, linestyle='--', alpha=0.3, color='gray')

# Legend
legend_elements = [
    Line2D([0], [0], marker=VEHICLE_TYPES[vtype]['marker'], color='w',
           markerfacecolor=VEHICLE_TYPES[vtype]['color'], markersize=12, label=vtype)
    for vtype in VEHICLE_TYPES.keys()
]
legend_elements.append(Line2D([0], [0], marker='o', color='w',
                              markerfacecolor='#004488', markersize=8, label='sensor (Idle)'))
legend_elements.append(Line2D([0], [0], marker='o', color='w',
                              markerfacecolor='#00ff88', markersize=8, label='sensor (Detecting)'))
ax.legend(handles=legend_elements, loc='upper right', fontsize=9, framealpha=0.95)

plt.tight_layout()
plt.show()