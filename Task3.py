# ============================================================
# TASK 3: DATA VISUALIZATION — Titanic Dataset
# Repository: CodeAlpha_DataVisualization
# ============================================================

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import warnings
warnings.filterwarnings('ignore')

# ---------- LOAD & PREPARE DATA ----------
df = sns.load_dataset('titanic')

# Clean data (same as EDA)
df['age'] = df.groupby('pclass')['age'].transform(lambda x: x.fillna(x.median()))
df['embarked'].fillna(df['embarked'].mode()[0], inplace=True)
df.drop('deck', axis=1, inplace=True)
df.dropna(inplace=True)
df['is_alone'] = ((df['sibsp'] == 0) & (df['parch'] == 0)).astype(int)
df['survived_label'] = df['survived'].map({0: 'Did Not Survive', 1: 'Survived'})
df['class_label'] = df['pclass'].map({1: '1st Class', 2: '2nd Class', 3: '3rd Class'})

# Color palette
colors = {'survived': '#2ecc71', 'not_survived': '#e74c3c',
          'male': '#3498db', 'female': '#e91e8c',
          '1st': '#f1c40f', '2nd': '#95a5a6', '3rd': '#e67e22'}

plt.style.use('seaborn-v0_8-whitegrid')

# ============================================================
# VISUALIZATION 1: Survival Overview Dashboard
# ============================================================
fig = plt.figure(figsize=(16, 6))
fig.suptitle('🚢 TITANIC — Survival Overview Dashboard', fontsize=20, fontweight='bold', y=1.02)

# 1a: Survival Count
ax1 = plt.subplot(1, 3, 1)
survived_counts = df['survived'].value_counts()
bars = ax1.bar(['Did Not Survive', 'Survived'], survived_counts.values,
               color=[colors['not_survived'], colors['survived']], edgecolor='white', linewidth=2)
for bar, count in zip(bars, survived_counts.values):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
             f'{count}\n({count/len(df)*100:.1f}%)', ha='center', fontsize=12, fontweight='bold')
ax1.set_title('Overall Survival', fontsize=14, fontweight='bold')
ax1.set_ylabel('Number of Passengers')
ax1.set_ylim(0, max(survived_counts.values) * 1.2)

# 1b: Survival by Gender
ax2 = plt.subplot(1, 3, 2)
gender_survival = df.groupby(['sex', 'survived']).size().unstack()
gender_survival.plot(kind='bar', ax=ax2, color=[colors['not_survived'], colors['survived']],
                     edgecolor='white', linewidth=1.5)
ax2.set_title('Survival by Gender', fontsize=14, fontweight='bold')
ax2.set_xlabel('')
ax2.set_ylabel('Number of Passengers')
ax2.set_xticklabels(['Female', 'Male'], rotation=0)
ax2.legend(['Did Not Survive', 'Survived'])

# 1c: Survival by Class
ax3 = plt.subplot(1, 3, 3)
class_survival = df.groupby(['pclass', 'survived']).size().unstack()
class_survival.plot(kind='bar', ax=ax3, color=[colors['not_survived'], colors['survived']],
                    edgecolor='white', linewidth=1.5)
ax3.set_title('Survival by Class', fontsize=14, fontweight='bold')
ax3.set_xlabel('')
ax3.set_xticklabels(['1st Class', '2nd Class', '3rd Class'], rotation=0)
ax3.legend(['Did Not Survive', 'Survived'])

plt.tight_layout()
plt.savefig("viz1_survival_overview.png", dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# VISUALIZATION 2: Age Distribution Analysis
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('📊 Age Distribution Analysis', fontsize=18, fontweight='bold')

# 2a: Overall Age Distribution with KDE
ax1 = axes[0]
sns.histplot(df['age'], bins=30, kde=True, color='#3498db', ax=ax1, alpha=0.7)
ax1.axvline(df['age'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df["age"].mean():.1f}')
ax1.axvline(df['age'].median(), color='green', linestyle='--', linewidth=2, label=f'Median: {df["age"].median():.1f}')
ax1.set_title('Age Distribution', fontsize=14, fontweight='bold')
ax1.legend(fontsize=10)

# 2b: Age by Survival
ax2 = axes[1]
sns.kdeplot(df[df['survived']==1]['age'], label='Survived', color=colors['survived'], fill=True, alpha=0.5, ax=ax2)
sns.kdeplot(df[df['survived']==0]['age'], label='Did Not Survive', color=colors['not_survived'], fill=True, alpha=0.5, ax=ax2)
ax2.set_title('Age Distribution by Survival', fontsize=14, fontweight='bold')
ax2.legend(fontsize=10)

# 2c: Age by Class (Box Plot)
ax3 = axes[2]
sns.boxplot(x='pclass', y='age', data=df, palette=['#f1c40f', '#95a5a6', '#e67e22'], ax=ax3)
ax3.set_xticklabels(['1st Class', '2nd Class', '3rd Class'])
ax3.set_title('Age by Passenger Class', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig("viz2_age_analysis.png", dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# VISUALIZATION 3: Fare Analysis
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('💰 Fare Analysis', fontsize=18, fontweight='bold')

# 3a: Fare Distribution
ax1 = axes[0]
sns.histplot(df['fare'], bins=40, kde=True, color='#9b59b6', ax=ax1, alpha=0.7)
ax1.set_title('Fare Distribution', fontsize=14, fontweight='bold')
ax1.set_xlabel('Fare ($)')

# 3b: Fare by Class (Violin Plot)
ax2 = axes[1]
sns.violinplot(x='pclass', y='fare', data=df, palette=['#f1c40f', '#95a5a6', '#e67e22'], ax=ax2, inner='quartile')
ax2.set_xticklabels(['1st Class', '2nd Class', '3rd Class'])
ax2.set_title('Fare by Class (Violin)', fontsize=14, fontweight='bold')
ax2.set_ylabel('Fare ($)')

# 3c: Fare vs Age Scatter
ax3 = axes[2]
scatter = ax3.scatter(df['age'], df['fare'], c=df['survived'], cmap='RdYlGn',
                      alpha=0.6, edgecolors='grey', linewidth=0.5, s=50)
ax3.set_xlabel('Age')
ax3.set_ylabel('Fare ($)')
ax3.set_title('Fare vs Age (Color = Survival)', fontsize=14, fontweight='bold')
plt.colorbar(scatter, ax=ax3, label='Survived (0=No, 1=Yes)')

plt.tight_layout()
plt.savefig("viz3_fare_analysis.png", dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# VISUALIZATION 4: Correlation Heatmap
# ============================================================
fig, ax = plt.subplots(figsize=(10, 8))
numeric_cols = df[['survived', 'pclass', 'age', 'sibsp', 'parch', 'fare', 'is_alone']]
corr = numeric_cols.corr()

mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdYlGn', center=0,
            square=True, linewidths=1, ax=ax, vmin=-1, vmax=1,
            annot_kws={'fontsize': 12, 'fontweight': 'bold'})
ax.set_title('🔥 Correlation Heatmap — Numeric Variables', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig("viz4_correlation_heatmap.png", dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# VISUALIZATION 5: Embarkation & Family Analysis
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('🚢 Embarkation & Family Analysis', fontsize=18, fontweight='bold')

# 5a: Survival by Embarkation Port
ax1 = axes[0]
port_labels = {'C': 'Cherbourg', 'Q': 'Queenstown', 'S': 'Southampton'}
embark_survival = df.groupby('embarked')['survived'].mean() * 100
bars = ax1.bar([port_labels.get(x, x) for x in embark_survival.index],
               embark_survival.values,
               color=['#2ecc71', '#e74c3c', '#3498db'], edgecolor='white', linewidth=2)
for bar, val in zip(bars, embark_survival.values):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             f'{val:.1f}%', ha='center', fontsize=12, fontweight='bold')
ax1.set_title('Survival Rate by Port', fontsize=14, fontweight='bold')
ax1.set_ylabel('Survival Rate (%)')
ax1.set_ylim(0, 70)

# 5b: Alone vs With Family
ax2 = axes[1]
alone_survival = df.groupby('is_alone')['survived'].mean() * 100
bars = ax2.bar(['With Family', 'Alone'], alone_survival.values,
               color=['#2ecc71', '#e74c3c'], edgecolor='white', linewidth=2)
for bar, val in zip(bars, alone_survival.values):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             f'{val:.1f}%', ha='center', fontsize=12, fontweight='bold')
ax2.set_title('Survival: Alone vs With Family', fontsize=14, fontweight='bold')
ax2.set_ylabel('Survival Rate (%)')
ax2.set_ylim(0, 60)

# 5c: SibSp & Parch Distribution
ax3 = axes[2]
family_size = df['sibsp'] + df['parch']
family_survival = df.groupby(family_size)['survived'].mean() * 100
ax3.plot(family_survival.index, family_survival.values, 'o-', color='#9b59b6',
         linewidth=2, markersize=8)
ax3.fill_between(family_survival.index, family_survival.values, alpha=0.2, color='#9b59b6')
ax3.set_title('Survival Rate by Family Size', fontsize=14, fontweight='bold')
ax3.set_xlabel('Family Size (SibSp + Parch)')
ax3.set_ylabel('Survival Rate (%)')

plt.tight_layout()
plt.savefig("viz5_embark_family.png", dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# VISUALIZATION 6: Comprehensive Dashboard
# ============================================================
fig = plt.figure(figsize=(20, 12))
fig.suptitle('🚢 TITANIC — Complete Data Story Dashboard',
             fontsize=22, fontweight='bold', y=1.01)

gs = gridspec.GridSpec(2, 4, hspace=0.4, wspace=0.4)

# Panel 1: Survival Pie
ax1 = fig.add_subplot(gs[0, 0])
survived_counts = df['survived'].value_counts()
ax1.pie(survived_counts, labels=['Did Not Survive', 'Survived'],
        autopct='%1.1f%%', colors=[colors['not_survived'], colors['survived']],
        startangle=90, explode=(0, 0.05), textprops={'fontsize': 10})
ax1.set_title('Survival Rate', fontweight='bold')

# Panel 2: Gender Survival
ax2 = fig.add_subplot(gs[0, 1])
sns.countplot(x='sex', hue='survived', data=df, ax=ax2,
              palette=[colors['not_survived'], colors['survived']])
ax2.set_title('Gender vs Survival', fontweight='bold')
ax2.set_xlabel('')
ax2.set_xticklabels(['Female', 'Male'])
ax2.legend(['Did Not Survive', 'Survived'], fontsize=8)

# Panel 3: Class Survival
ax3 = fig.add_subplot(gs[0, 2])
sns.countplot(x='pclass', hue='survived', data=df, ax=ax3,
              palette=[colors['not_survived'], colors['survived']])
ax3.set_title('Class vs Survival', fontweight='bold')
ax3.set_xticklabels(['1st', '2nd', '3rd'])
ax3.legend(['Did Not Survive', 'Survived'], fontsize=8)

# Panel 4: Age Histogram
ax4 = fig.add_subplot(gs[0, 3])
ax4.hist(df['age'], bins=25, color='#3498db', edgecolor='white', alpha=0.8)
ax4.set_title('Age Distribution', fontweight='bold')
ax4.set_xlabel('Age')

# Panel 5: Fare by Class (Box)
ax5 = fig.add_subplot(gs[1, 0])
sns.boxplot(x='pclass', y='fare', data=df, ax=ax5, palette=['#f1c40f', '#95a5a6', '#e67e22'])
ax5.set_title('Fare by Class', fontweight='bold')
ax5.set_xticklabels(['1st', '2nd', '3rd'])

# Panel 6: Embarkation
ax6 = fig.add_subplot(gs[1, 1])
sns.countplot(x='embarked', hue='survived', data=df, ax=ax6,
              palette=[colors['not_survived'], colors['survived']])
ax6.set_title('Port vs Survival', fontweight='bold')
ax6.legend(['Did Not Survive', 'Survived'], fontsize=8)

# Panel 7: Family Size
ax7 = fig.add_subplot(gs[1, 2])
family_size = df['sibsp'] + df['parch']
family_survival_rate = df.groupby(family_size)['survived'].mean() * 100
ax7.bar(family_survival_rate.index, family_survival_rate.values, color='#9b59b6', edgecolor='white')
ax7.set_title('Survival by Family Size', fontweight='bold')
ax7.set_xlabel('Family Size')
ax7.set_ylabel('Survival %')

# Panel 8: Key Stats
ax8 = fig.add_subplot(gs[1, 3])
ax8.axis('off')
stats_text = f"""
📊 KEY STATISTICS
━━━━━━━━━━━━━━━━━
Total Passengers: {len(df)}
Overall Survival: {df['survived'].mean()*100:.1f}%

Female Survival: {df[df['sex']=='female']['survived'].mean()*100:.1f}%
Male Survival: {df[df['sex']=='male']['survived'].mean()*100:.1f}%

1st Class Survival: {df[df['pclass']==1]['survived'].mean()*100:.1f}%
2nd Class Survival: {df[df['pclass']==2]['survived'].mean()*100:.1f}%
3rd Class Survival: {df[df['pclass']==3]['survived'].mean()*100:.1f}%

Average Age: {df['age'].mean():.1f} years
Average Fare: ${df['fare'].mean():.2f}
"""
ax8.text(0.05, 0.95, stats_text, transform=ax8.transAxes, fontsize=11,
         verticalalignment='top', fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

plt.savefig("viz6_complete_dashboard.png", dpi=150, bbox_inches='tight')
plt.show()

print("\n✅ ALL VISUALIZATIONS GENERATED SUCCESSFULLY!")
print("📸 Saved files: viz1 through viz6 PNG files")