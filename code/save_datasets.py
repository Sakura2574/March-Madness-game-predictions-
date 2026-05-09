"""保存男子和女子的训练数据集为CSV"""
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

base = r'C:\Users\86155\Desktop\kaggle\march-machine-learning-mania-2026'
data_path = base + r'/data/'
out_path = base + r'/output/'

# ====================================================================
# 男子训练数据集
# ====================================================================
print("="*50)
print("构建男子训练数据集")
print("="*50)

df_MRegularSeasonDetailedResults = pd.read_csv(data_path+'MRegularSeasonDetailedResults.csv')
df_MNCAATourneyCompactResults = pd.read_csv(data_path+'MNCAATourneyCompactResults.csv')
df_MMasseyOrdinals = pd.read_csv(data_path+'MMasseyOrdinals.csv')
df_summary9 = pd.read_csv(out_path+'Mteam_regular_season_summary9.csv')
df_summary9 = df_summary9[df_summary9['Season'] >= 2003].copy()

# summary10
df_detail = df_MRegularSeasonDetailedResults.copy()
win_df = df_detail[['Season','WTeamID','WFGM','WFGA','WFGM3','WFGA3','WFTM','WFTA','WAst','WTO']].copy()
win_df.columns = ['Season','TeamID','FGM','FGA','FGM3','FGA3','FTM','FTA','Ast','TO']
lose_df = df_detail[['Season','LTeamID','LFGM','LFGA','LFGM3','LFGA3','LFTM','LFTA','LAst','LTO']].copy()
lose_df.columns = ['Season','TeamID','FGM','FGA','FGM3','FGA3','FTM','FTA','Ast','TO']
team_game_stats = pd.concat([win_df, lose_df], ignore_index=True)
team_agg = team_game_stats.groupby(['Season','TeamID']).agg({
    'FGM':'sum','FGA':'sum','FGM3':'sum','FGA3':'sum',
    'FTM':'sum','FTA':'sum','Ast':'sum','TO':'sum'
}).reset_index()
games = df_summary9[['Season','TeamID','total_games']].copy()
team_agg = team_agg.merge(games, on=['Season','TeamID'], how='left')
team_agg['fg_pct'] = team_agg['FGM'] / team_agg['FGA'].replace(0, np.nan)
team_agg['fg3_pct'] = team_agg['FGM3'] / team_agg['FGA3'].replace(0, np.nan)
team_agg['ft_pct'] = team_agg['FTM'] / team_agg['FTA'].replace(0, np.nan)
team_agg['ast_per_game'] = team_agg['Ast'] / team_agg['total_games']
team_agg['to_per_game'] = team_agg['TO'] / team_agg['total_games']
new_features = team_agg[['Season','TeamID','fg_pct','fg3_pct','ft_pct','ast_per_game','to_per_game']].copy()
summary10 = df_summary9.merge(new_features, on=['Season','TeamID'], how='left').fillna(0)

# summary11
win_cols = ['Season','WTeamID','WFGM','WFGA','WFGM3','WFGA3','WFTM','WFTA','WAst','WTO','WScore','LScore','DayNum']
lose_cols = ['Season','LTeamID','LFGM','LFGA','LFGM3','LFGA3','LFTM','LFTA','LAst','LTO','LScore','WScore','DayNum']
df_win = df_detail[win_cols].copy()
df_win.columns = ['Season','TeamID','FGM','FGA','FGM3','FGA3','FTM','FTA','Ast','TO','Points','OppPoints','DayNum']
df_lose = df_detail[lose_cols].copy()
df_lose.columns = ['Season','TeamID','FGM','FGA','FGM3','FGA3','FTM','FTA','Ast','TO','Points','OppPoints','DayNum']
df_games = pd.concat([df_win, df_lose], ignore_index=True)
df_games = df_games.sort_values(['Season','TeamID','DayNum']).reset_index(drop=True)
last10 = df_games.groupby(['Season','TeamID']).tail(10).copy()
last10_agg = last10.groupby(['Season','TeamID']).agg(
    last10_games=('Points','count'), last10_wins=('Points', lambda x: (x > 0).sum()),
    last10_points=('Points','sum'), last10_opp_points=('OppPoints','sum'),
    last10_fgm=('FGM','sum'), last10_fga=('FGA','sum'),
    last10_fgm3=('FGM3','sum'), last10_fga3=('FGA3','sum'),
    last10_ftm=('FTM','sum'), last10_fta=('FTA','sum'),
    last10_ast=('Ast','sum'), last10_to=('TO','sum'),
).reset_index()
g = last10_agg['last10_games']
last10_agg['last10_win_rate'] = last10_agg['last10_wins'] / g
last10_agg['last10_avg_points'] = last10_agg['last10_points'] / g
last10_agg['last10_avg_opp_points'] = last10_agg['last10_opp_points'] / g
last10_agg['last10_avg_point_diff'] = (last10_agg['last10_points'] - last10_agg['last10_opp_points']) / g
last10_agg['last10_fg_pct'] = last10_agg['last10_fgm'] / last10_agg['last10_fga'].replace(0, np.nan)
last10_agg['last10_fg3_pct'] = last10_agg['last10_fgm3'] / last10_agg['last10_fga3'].replace(0, np.nan)
last10_agg['last10_ft_pct'] = last10_agg['last10_ftm'] / last10_agg['last10_fta'].replace(0, np.nan)
last10_agg['last10_ast_per_game'] = last10_agg['last10_ast'] / g
last10_agg['last10_to_per_game'] = last10_agg['last10_to'] / g
new_feats = last10_agg[['Season','TeamID',
    'last10_win_rate','last10_avg_points','last10_avg_opp_points','last10_avg_point_diff',
    'last10_fg_pct','last10_fg3_pct','last10_ft_pct','last10_ast_per_game','last10_to_per_game'
]].fillna(0)
summary11 = summary10.merge(new_feats, on=['Season','TeamID'], how='left').fillna(0)

# summary12
df_rank = df_MMasseyOrdinals.copy()
df_rank_filtered = df_rank[df_rank['RankingDayNum'] > 50].copy()
df_rank_last = df_rank_filtered.sort_values('RankingDayNum').groupby(
    ['Season','TeamID','SystemName']).last().reset_index()
season_rank = df_rank_last.groupby(['Season','TeamID'])['OrdinalRank'].agg(season_avg_rank='mean').reset_index()
summary12 = summary11.merge(season_rank, on=['Season','TeamID'], how='left')
summary12['season_avg_rank'] = summary12['season_avg_rank'].fillna(400)

# 训练数据
feat_cols = [
    'win_rate','avg_points','avg_opp_points','avg_point_diff',
    'Seed','conference_strength','coach_strength',
    'played_ncaa','recent_3year_ncaa_win_rate',
    'fg_pct','fg3_pct','ft_pct','ast_per_game','to_per_game',
    'last10_win_rate','last10_avg_points','last10_avg_opp_points',
    'last10_avg_point_diff','last10_fg_pct','last10_fg3_pct',
    'last10_ft_pct','last10_ast_per_game','last10_to_per_game',
    'season_avg_rank'
]
feat_dict = {}
for _, row in summary12.iterrows():
    key = (int(row['Season']), int(row['TeamID']))
    feat_dict[key] = row[feat_cols].values.astype(np.float32)

diff_indices = [0, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 23]
diff_names = ['win_rate_diff','point_diff_diff','seed_diff','conf_str_diff',
              'ncaa_cnt_diff','ncaa_win_rate_diff','fg_pct_diff','fg3_pct_diff',
              'ft_pct_diff','ast_diff','to_diff','rank_diff']

train_samples = []
for _, row in df_MNCAATourneyCompactResults.iterrows():
    season, wteam, lteam = int(row['Season']), int(row['WTeamID']), int(row['LTeamID'])
    key_w, key_l = (season, wteam), (season, lteam)
    if key_w not in feat_dict or key_l not in feat_dict:
        continue
    f_w, f_l = feat_dict[key_w], feat_dict[key_l]
    diffs_w = [f_w[i] - f_l[i] for i in diff_indices]
    train_samples.append(list(f_w) + list(f_l) + diffs_w + [1])
    train_samples.append(list(f_l) + list(f_w) + [-d for d in diffs_w] + [0])

t1_cols = [f'Team1_{c}' for c in feat_cols]
t2_cols = [f'Team2_{c}' for c in feat_cols]
df_train_men = pd.DataFrame(train_samples, columns=t1_cols + t2_cols + diff_names + ['y'])
df_train_men.to_csv(out_path+'Mtrain_dataset.csv', index=False)
print(f'男子训练集: {len(df_train_men)} 行 x {len(df_train_men.columns)} 列')
print(f'已保存: Mtrain_dataset.csv')

# ====================================================================
# 女子训练数据集
# ====================================================================
print("\n" + "="*50)
print("构建女子训练数据集")
print("="*50)

df_WRegularSeasonCompactResults = pd.read_csv(data_path+'WRegularSeasonCompactResults.csv')
df_WNCAATourneyCompactResults = pd.read_csv(data_path+'WNCAATourneyCompactResults.csv')
df_WRegularSeasonDetailedResults = pd.read_csv(data_path+'WRegularSeasonDetailedResults.csv')
df_WNCAATourneySeeds = pd.read_csv(data_path+'WNCAATourneySeeds.csv')
df_WTeamConferences = pd.read_csv(data_path+'WTeamConferences.csv')

# 基础汇总
df_compact = df_WRegularSeasonCompactResults.copy()
win = df_compact[['Season','WTeamID','WScore','LScore']].copy()
win.columns = ['Season','TeamID','Points','OppPoints']; win['Win'] = 1
lose = df_compact[['Season','LTeamID','LScore','WScore']].copy()
lose.columns = ['Season','TeamID','Points','OppPoints']; lose['Win'] = 0
all_games = pd.concat([win, lose], ignore_index=True)
w_summary = all_games.groupby(['Season','TeamID']).agg(
    total_games=('Win','count'), total_wins=('Win','sum'),
    total_points=('Points','sum'), total_opp_points=('OppPoints','sum')
).reset_index()
w_summary['win_rate'] = w_summary['total_wins'] / w_summary['total_games']
w_summary['avg_points'] = w_summary['total_points'] / w_summary['total_games']
w_summary['avg_opp_points'] = w_summary['total_opp_points'] / w_summary['total_games']
w_summary['avg_point_diff'] = w_summary['avg_points'] - w_summary['avg_opp_points']

# 种子
df_seeds = df_WNCAATourneySeeds.copy()
df_seeds['Seed'] = df_seeds['Seed'].str[1:].str.rstrip('ab').astype(int)
w_summary = w_summary.merge(df_seeds[['Season','TeamID','Seed']], on=['Season','TeamID'], how='left')
w_summary['Seed'] = w_summary['Seed'].fillna(17)

# 联盟强度
df_conf = df_WTeamConferences.copy()
w_summary = w_summary.merge(df_conf[['Season','TeamID','ConfAbbrev']], on=['Season','TeamID'], how='left')
conf_strength = w_summary.groupby(['Season','ConfAbbrev'])['avg_point_diff'].mean().reset_index()
conf_strength.columns = ['Season','ConfAbbrev','conference_strength']
w_summary = w_summary.merge(conf_strength, on=['Season','ConfAbbrev'], how='left')
min_val = w_summary['conference_strength'].min()
w_summary['conference_strength'] = w_summary['conference_strength'].fillna(min_val - 2)

# NCAA历史
df_tourney = df_WNCAATourneyCompactResults.copy()
ncaa_features = []
for season in sorted(w_summary['Season'].unique()):
    past = df_tourney[df_tourney['Season'] < season]
    if past.empty: continue
    all_teams = set(past['WTeamID']) | set(past['LTeamID'])
    for tid in all_teams:
        wins = len(past[past['WTeamID'] == tid])
        losses = len(past[past['LTeamID'] == tid])
        recent = past[past['Season'] >= season - 3]
        r_wins = len(recent[recent['WTeamID'] == tid])
        r_total = len(recent[recent['WTeamID'] == tid]) + len(recent[recent['LTeamID'] == tid])
        ncaa_features.append({'Season': season, 'TeamID': tid,
            'played_ncaa': wins + losses,
            'recent_3year_ncaa_win_rate': r_wins / r_total if r_total > 0 else 0})
df_ncaa_feat = pd.DataFrame(ncaa_features)
w_summary = w_summary.merge(df_ncaa_feat, on=['Season','TeamID'], how='left')
w_summary['played_ncaa'] = w_summary['played_ncaa'].fillna(0)
w_summary['recent_3year_ncaa_win_rate'] = w_summary['recent_3year_ncaa_win_rate'].fillna(0)

# 详细统计
df_detail_w = df_WRegularSeasonDetailedResults.copy()
win_d = df_detail_w[['Season','WTeamID','WFGM','WFGA','WFGM3','WFGA3','WFTM','WFTA','WAst','WTO']].copy()
win_d.columns = ['Season','TeamID','FGM','FGA','FGM3','FGA3','FTM','FTA','Ast','TO']
lose_d = df_detail_w[['Season','LTeamID','LFGM','LFGA','LFGM3','LFGA3','LFTM','LFTA','LAst','LTO']].copy()
lose_d.columns = ['Season','TeamID','FGM','FGA','FGM3','FGA3','FTM','FTA','Ast','TO']
detail_all = pd.concat([win_d, lose_d], ignore_index=True)
detail_agg = detail_all.groupby(['Season','TeamID']).agg({
    'FGM':'sum','FGA':'sum','FGM3':'sum','FGA3':'sum',
    'FTM':'sum','FTA':'sum','Ast':'sum','TO':'sum'
}).reset_index()
detail_agg = detail_agg.merge(w_summary[['Season','TeamID','total_games']], on=['Season','TeamID'], how='left')
detail_agg['fg_pct'] = detail_agg['FGM'] / detail_agg['FGA'].replace(0, np.nan)
detail_agg['fg3_pct'] = detail_agg['FGM3'] / detail_agg['FGA3'].replace(0, np.nan)
detail_agg['ft_pct'] = detail_agg['FTM'] / detail_agg['FTA'].replace(0, np.nan)
detail_agg['ast_per_game'] = detail_agg['Ast'] / detail_agg['total_games']
detail_agg['to_per_game'] = detail_agg['TO'] / detail_agg['total_games']
w_detail_feat = detail_agg[['Season','TeamID','fg_pct','fg3_pct','ft_pct','ast_per_game','to_per_game']]
w_summary = w_summary.merge(w_detail_feat, on=['Season','TeamID'], how='left').fillna(0)

# 最近10场
win_cols_w = ['Season','WTeamID','WFGM','WFGA','WFGM3','WFGA3','WFTM','WFTA','WAst','WTO','WScore','LScore','DayNum']
lose_cols_w = ['Season','LTeamID','LFGM','LFGA','LFGM3','LFGA3','LFTM','LFTA','LAst','LTO','LScore','WScore','DayNum']
df_w2 = df_detail_w[win_cols_w].copy()
df_w2.columns = ['Season','TeamID','FGM','FGA','FGM3','FGA3','FTM','FTA','Ast','TO','Points','OppPoints','DayNum']
df_l2 = df_detail_w[lose_cols_w].copy()
df_l2.columns = ['Season','TeamID','FGM','FGA','FGM3','FGA3','FTM','FTA','Ast','TO','Points','OppPoints','DayNum']
games_w = pd.concat([df_w2, df_l2], ignore_index=True)
games_w = games_w.sort_values(['Season','TeamID','DayNum']).reset_index(drop=True)
last10_w = games_w.groupby(['Season','TeamID']).tail(10).copy()
l10_agg = last10_w.groupby(['Season','TeamID']).agg(
    last10_games=('Points','count'), last10_wins=('Points', lambda x: (x > 0).sum()),
    last10_points=('Points','sum'), last10_opp_points=('OppPoints','sum'),
    last10_fgm=('FGM','sum'), last10_fga=('FGA','sum'),
    last10_fgm3=('FGM3','sum'), last10_fga3=('FGA3','sum'),
    last10_ftm=('FTM','sum'), last10_fta=('FTA','sum'),
    last10_ast=('Ast','sum'), last10_to=('TO','sum'),
).reset_index()
g = l10_agg['last10_games']
l10_agg['last10_win_rate'] = l10_agg['last10_wins'] / g
l10_agg['last10_avg_points'] = l10_agg['last10_points'] / g
l10_agg['last10_avg_opp_points'] = l10_agg['last10_opp_points'] / g
l10_agg['last10_avg_point_diff'] = (l10_agg['last10_points'] - l10_agg['last10_opp_points']) / g
l10_agg['last10_fg_pct'] = l10_agg['last10_fgm'] / l10_agg['last10_fga'].replace(0, np.nan)
l10_agg['last10_fg3_pct'] = l10_agg['last10_fgm3'] / l10_agg['last10_fga3'].replace(0, np.nan)
l10_agg['last10_ft_pct'] = l10_agg['last10_ftm'] / l10_agg['last10_fta'].replace(0, np.nan)
l10_agg['last10_ast_per_game'] = l10_agg['last10_ast'] / g
l10_agg['last10_to_per_game'] = l10_agg['last10_to'] / g
l10_feats = l10_agg[['Season','TeamID',
    'last10_win_rate','last10_avg_points','last10_avg_opp_points','last10_avg_point_diff',
    'last10_fg_pct','last10_fg3_pct','last10_ft_pct','last10_ast_per_game','last10_to_per_game'
]].fillna(0)
w_summary = w_summary.merge(l10_feats, on=['Season','TeamID'], how='left').fillna(0)

# 训练数据
feat_cols_w = [
    'win_rate','avg_points','avg_opp_points','avg_point_diff',
    'Seed','conference_strength',
    'played_ncaa','recent_3year_ncaa_win_rate',
    'fg_pct','fg3_pct','ft_pct','ast_per_game','to_per_game',
    'last10_win_rate','last10_avg_points','last10_avg_opp_points',
    'last10_avg_point_diff','last10_fg_pct','last10_fg3_pct',
    'last10_ft_pct','last10_ast_per_game','last10_to_per_game'
]
feat_dict_w = {}
for _, row in w_summary.iterrows():
    key = (int(row['Season']), int(row['TeamID']))
    feat_dict_w[key] = row[feat_cols_w].values.astype(np.float32)

diff_indices_w = [0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
diff_names_w = ['win_rate_diff','point_diff_diff','seed_diff','conf_str_diff',
              'ncaa_cnt_diff','ncaa_win_rate_diff','fg_pct_diff','fg3_pct_diff',
              'ft_pct_diff','ast_diff','to_diff']

train_samples_w = []
for _, row in df_WNCAATourneyCompactResults.iterrows():
    season, wteam, lteam = int(row['Season']), int(row['WTeamID']), int(row['LTeamID'])
    key_w, key_l = (season, wteam), (season, lteam)
    if key_w not in feat_dict_w or key_l not in feat_dict_w:
        continue
    f_w, f_l = feat_dict_w[key_w], feat_dict_w[key_l]
    diffs_w = [f_w[i] - f_l[i] for i in diff_indices_w]
    train_samples_w.append(list(f_w) + list(f_l) + diffs_w + [1])
    train_samples_w.append(list(f_l) + list(f_w) + [-d for d in diffs_w] + [0])

t1_cols_w = [f'Team1_{c}' for c in feat_cols_w]
t2_cols_w = [f'Team2_{c}' for c in feat_cols_w]
df_train_women = pd.DataFrame(train_samples_w, columns=t1_cols_w + t2_cols_w + diff_names_w + ['y'])
df_train_women.to_csv(out_path+'Wtrain_dataset.csv', index=False)
print(f'女子训练集: {len(df_train_women)} 行 x {len(df_train_women.columns)} 列')
print(f'已保存: Wtrain_dataset.csv')
print('\n全部完成！')
