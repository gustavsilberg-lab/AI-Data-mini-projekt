import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import warnings
warnings.filterwarnings('ignore')

# 1. Indlæs data

train = pd.read_csv('/mnt/user-data/uploads/DailyDelhiClimateTrain.csv', parse_dates=['date'])
test = pd.read_csv('/mnt/user-data/uploads/DailyDelhiClimateTest.csv', parse_dates=['date'])

# Kombiner til ét datasæt
df = pd.concat([train, test], ignore_index=True).sort_values('date').reset_index(drop=True)
print("Samlet datasæt:", df.shape)
print("Periode:", df['date'].min().date(), "til", df['date'].max().date())

# 2. Outlier-analyse: meanpressure

print("\n=== Outlier-analyse: meanpressure ===")
print(f"Min: {df['meanpressure'].min():.2f}")
print(f"Max: {df['meanpressure'].max():.2f}")
print(f"Std: {df['meanpressure'].std():.2f}")
print(f"IQR-baserede outliers (udenfor 1.5*IQR):")
Q1 = df['meanpressure'].quantile(0.25)
Q3 = df['meanpressure'].quantile(0.75)
IQR = Q3 - Q1
outliers = df[(df['meanpressure'] < Q1 - 1.5*IQR) | (df['meanpressure'] > Q3 + 1.5*IQR)]
print(outliers[['date','meanpressure']])

# Ret åbenlyse outliers (7679 og -3 er fejlmålinger, sæt til NaN og interpoler)
df_clean = df.copy()
df_clean.loc[df_clean['meanpressure'] > 1100, 'meanpressure'] = np.nan
df_clean.loc[df_clean['meanpressure'] < 800, 'meanpressure'] = np.nan
df_clean['meanpressure'] = df_clean['meanpressure'].interpolate(method='linear')
print(f"\nEfter outlier-korrektion:")
print(f"  Min: {df_clean['meanpressure'].min():.2f}")
print(f"  Max: {df_clean['meanpressure'].max():.2f}")

# 3. Beregn rullende statistikker (støjvurdering)

cols = ['meantemp', 'humidity', 'wind_speed', 'meanpressure']

# Rullende standardafvigelse (lokalt støjniveau)

for col in cols:
    df_clean[f'{col}_rollstd'] = df_clean[col].rolling(window=30, center=True).std()

print("\n=== Rullende standardafvigelse (gennemsnit over hele periode) ===")
for col in cols:
    print(f"  {col}: {df_clean[f'{col}_rollstd'].mean():.3f}")

# 4. Figur 1: Rådata visualisering (alle 4 variable)

fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
colors = ['#E74C3C', '#3498DB', '#2ECC71', '#9B59B6']
labels = ['Middeltemperatur (°C)', 'Luftfugtighed (%)', 'Vindhastighed (km/t)', 'Lufttryk (hPa)']

for i, (col, color, label) in enumerate(zip(cols, colors, labels)):
    axes[i].plot(df_clean['date'], df_clean[col], color=color, linewidth=0.7, alpha=0.8)
    axes[i].set_ylabel(label, fontsize=10)
    axes[i].grid(True, alpha=0.3)
    axes[i].set_facecolor('#FAFAFA')
    # Tilføj rullende gennemsnit
    roll_mean = df_clean[col].rolling(window=30, center=True).mean()
    axes[i].plot(df_clean['date'], roll_mean, color='black', linewidth=1.5, alpha=0.7, label='30-dages glidende gns.')
    if i == 0:
        axes[i].legend(fontsize=9)

axes[0].set_title('Delhi Klimadata 2013–2017: Rådata med 30-dages glidende gennemsnit', fontsize=13, fontweight='bold')
axes[-1].set_xlabel('Dato', fontsize=10)
plt.tight_layout()
plt.savefig('/home/claude/fig4_raw_timeseries.png', dpi=150)
plt.close()
print("\nGemt: fig4_raw_timeseries.png")

# 5. Figur 2: Støjvurdering – rullende standardafvigelse

fig, axes = plt.subplots(2, 2, figsize=(14, 8))
axes = axes.flatten()

for i, (col, color, label) in enumerate(zip(cols, colors, labels)):
    axes[i].plot(df_clean['date'], df_clean[f'{col}_rollstd'],
                 color=color, linewidth=0.8, alpha=0.85)
    mean_std = df_clean[f'{col}_rollstd'].mean()
    axes[i].axhline(mean_std, color='black', linestyle='--', linewidth=1.2,
                    label=f'Gns. std = {mean_std:.2f}')
    axes[i].set_title(f'Lokalt støjniveau: {col}', fontweight='bold', fontsize=11)
    axes[i].set_ylabel('Rullende std (30 dage)')
    axes[i].set_xlabel('Dato')
    axes[i].legend(fontsize=9)
    axes[i].grid(True, alpha=0.3)
    axes[i].set_facecolor('#FAFAFA')

plt.suptitle('Støjvurdering: Rullende standardafvigelse (vindue=30 dage)', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/claude/fig5_noise_assessment.png', dpi=150)
plt.close()
print("Gemt: fig5_noise_assessment.png")

# 6. Vinduesmetoden (glidende gennemsnit)

window_sizes = [7, 14, 30]

df_smoothed = df_clean.copy()
for w in window_sizes:
    for col in cols:
        df_smoothed[f'{col}_ma{w}'] = df_clean[col].rolling(window=w, center=True).mean()

print("\n=== Vinduesmetoden – eksempel (meantemp) ===")
print(f"Original std: {df_clean['meantemp'].std():.3f}")
for w in window_sizes:
    smoothed_std = df_smoothed[f'meantemp_ma{w}'].std()
    print(f"  MA({w}) std: {smoothed_std:.3f}  (reduktion: {(1 - smoothed_std/df_clean['meantemp'].std())*100:.1f}%)")

# 7. Figur 3: Før og efter præprocessering (meantemp)

fig, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=True)

# Rådata

axes[0].plot(df_clean['date'], df_clean['meantemp'], color='#E74C3C', linewidth=0.6, alpha=0.8, label='Rådata')
axes[0].set_ylabel('Temperatur (°C)', fontsize=10)
axes[0].set_title('Middeltemperatur – FØR præprocessering (rådata)', fontweight='bold', fontsize=11)
axes[0].legend(fontsize=9)
axes[0].grid(True, alpha=0.3)
axes[0].set_facecolor('#FAFAFA')

# 7-dages glidende gennemsnit

axes[1].plot(df_clean['date'], df_clean['meantemp'], color='#E74C3C', linewidth=0.4, alpha=0.3, label='Rådata')
axes[1].plot(df_smoothed['date'], df_smoothed['meantemp_ma7'], color='#C0392B', linewidth=1.8,
             label='MA(7) – ugentlig udjævning')
axes[1].set_ylabel('Temperatur (°C)', fontsize=10)
axes[1].set_title('EFTER præprocessering: 7-dages glidende gennemsnit (MA7)', fontweight='bold', fontsize=11)
axes[1].legend(fontsize=9)
axes[1].grid(True, alpha=0.3)
axes[1].set_facecolor('#FAFAFA')

# 30-dages glidende gennemsnit

axes[2].plot(df_clean['date'], df_clean['meantemp'], color='#E74C3C', linewidth=0.4, alpha=0.3, label='Rådata')
axes[2].plot(df_smoothed['date'], df_smoothed['meantemp_ma30'], color='#922B21', linewidth=2.2,
             label='MA(30) – månedlig udjævning')
axes[2].set_ylabel('Temperatur (°C)', fontsize=10)
axes[2].set_title('EFTER præprocessering: 30-dages glidende gennemsnit (MA30)', fontweight='bold', fontsize=11)
axes[2].legend(fontsize=9)
axes[2].grid(True, alpha=0.3)
axes[2].set_facecolor('#FAFAFA')
axes[2].set_xlabel('Dato', fontsize=10)

plt.suptitle('Vinduesmetoden på Middeltemperatur: Før og efter præprocessering', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/claude/fig6_before_after_temp.png', dpi=150)
plt.close()
print("Gemt: fig6_before_after_temp.png")

# 8. Figur 4: Alle 4 variable – før og efter MA(14)

fig, axes = plt.subplots(4, 2, figsize=(16, 14))

for i, (col, color, label) in enumerate(zip(cols, colors, labels)):
    # Før
    axes[i][0].plot(df_clean['date'], df_clean[col], color=color, linewidth=0.6, alpha=0.8)
    axes[i][0].set_ylabel(label, fontsize=9)
    axes[i][0].set_title(f'{col} – FØR (rådata)', fontweight='bold', fontsize=10)
    axes[i][0].grid(True, alpha=0.3)
    axes[i][0].set_facecolor('#FAFAFA')

    # Efter MA(14)
    axes[i][1].plot(df_smoothed['date'], df_smoothed[f'{col}_ma14'], color=color, linewidth=1.5)
    axes[i][1].set_title(f'{col} – EFTER MA(14)', fontweight='bold', fontsize=10)
    axes[i][1].grid(True, alpha=0.3)
    axes[i][1].set_facecolor('#FAFAFA')

axes[-1][0].set_xlabel('Dato', fontsize=9)
axes[-1][1].set_xlabel('Dato', fontsize=9)

plt.suptitle('Alle variable: Rådata (venstre) vs. 14-dages glidende gennemsnit (højre)',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/claude/fig7_all_before_after.png', dpi=150)
plt.close()
print("Gemt: fig7_all_before_after.png")

# 9. Opsummering

print("\n=== Opsummering af støjreduktion (std) ===")
print(f"{'Variabel':<20} {'Original':>10} {'MA(7)':>10} {'MA(14)':>10} {'MA(30)':>10}")
for col in cols:
    orig = df_clean[col].std()
    ma7 = df_smoothed[f'{col}_ma7'].std()
    ma14 = df_smoothed[f'{col}_ma14'].std()
    ma30 = df_smoothed[f'{col}_ma30'].std()
    print(f"{col:<20} {orig:>10.3f} {ma7:>10.3f} {ma14:>10.3f} {ma30:>10.3f}")

print("\n✅ Workshop 2 analyse færdig!")
