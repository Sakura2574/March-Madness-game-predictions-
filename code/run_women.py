"""女子比赛 - 向量化预测版本"""
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import warnings, time
warnings.filterwarnings('ignore')

base = r'C:\Users\86155\Desktop\kaggle\march-machine-learning-mania-2026'
data_path = base + r'/data/'
out_path = base + r'/output/'

# ===== 1. 加载 =====
df_WTeams = pd.read_csv(data_path+'WTeams.csv')
df_WNCAATourneySeeds = pd.read_csv(data_path+'WNCAATourneySeeds.csv')
df_WRegularSeasonCompactResults = pd.read_csv(data_path+'WRegularSeasonCompactResults.csv')
df_WNCAATourneyCompactResults = pd.read_csv(data_path+'WNCAATourneyCompactResults.csv')
df_WRegularSeasonDetailedResults = pd.read_csv(data_path+'WRegularSeasonDetailedResults.csv')
df_WTeamConferences = pd.read_csv(data_path+'WTeamConferences.csv')
print('数据加载完成')

# ===== 2. 基础赛季汇总（从紧凑数据构建） =====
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
print(f'基础汇总: {len(w_summary)} 行')

# ===== 3. 种子 =====
df_seeds = df_WNCAATourneySeeds.copy()
df_seeds['Seed'] = df_seeds['Seed'].str[1:].str.rstrip('ab').astype(int)
w_summary = w_summary.merge(df_seeds[['Season','TeamID','Seed']], on=['Season','TeamID'], how='left')
w_summary['Seed'] = w_summary['Seed'].fillna(17)

# ===== 4. 联盟强度 =====
df_conf = df_WTeamConferences.copy()
w_summary = w_summary.merge(df_conf[['Season','TeamID','ConfAbbrev']], on=['Season','TeamID'], how='left')
conf_strength = w_summary.groupby(['Season','ConfAbbrev'])['avg_point_diff'].mean().reset_index()
conf_strength.columns = ['Season','ConfAbbrev','conference_strength']
w_summary = w_summary.merge(conf_strength, on=['Season','ConfAbbrev'], how='left')
min_val = w_summary['conference_strength'].min()
w_summary['conference_strength'] = w_summary['conference_strength'].fillna(min_val - 2)
print('联盟强度完成')

# ===== 5. NCAA历史特征 =====
df_tourney = df_WNCAATourneyCompactResults.copy()
ncaa_features = []
for season in sorted(w_summary['Season'].unique()):
    past = df_tourney[df_tourney['Season'] < season]
    if past.empty:
        continue
    all_teams = set(past['WTeamID']) | set(past['LTeamID'])
    for tid in all_teams:
        wins = len(past[past['WTeamID'] == tid])
        losses = len(past[past['LTeamID'] == tid])
        recent = past[past['Season'] >= season - 3]
        r_wins = len(recent[recent['WTeamID'] == tid])
        r_total = len(recent[recent['WTeamID'] == tid]) + len(recent[recent['LTeamID'] == tid])
        ncaa_features.append({
            'Season': season, 'TeamID': tid,
            'played_ncaa': wins + losses,
            'recent_3year_ncaa_win_rate': r_wins / r_total if r_total > 0 else 0
        })
df_ncaa_feat = pd.DataFrame(ncaa_features)
w_summary = w_summary.merge(df_ncaa_feat, on=['Season','TeamID'], how='left')
w_summary['played_ncaa'] = w_summary['played_ncaa'].fillna(0)
w_summary['recent_3year_ncaa_win_rate'] = w_summary['recent_3year_ncaa_win_rate'].fillna(0)
print('NCAA历史特征完成')

# ===== 6. 详细技术统计 =====
df_detail = df_WRegularSeasonDetailedResults.copy()
win_d = df_detail[['Season','WTeamID','WFGM','WFGA','WFGM3','WFGA3','WFTM','WFTA','WAst','WTO']].copy()
win_d.columns = ['Season','TeamID','FGM','FGA','FGM3','FGA3','FTM','FTA','Ast','TO']
lose_d = df_detail[['Season','LTeamID','LFGM','LFGA','LFGM3','LFGA3','LFTM','LFTA','LAst','LTO']].copy()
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
print('详细统计完成')

# ===== 7. 最近10场 =====
win_cols = ['Season','WTeamID','WFGM','WFGA','WFGM3','WFGA3','WFTM','WFTA','WAst','WTO','WScore','LScore','DayNum']
lose_cols = ['Season','LTeamID','LFGM','LFGA','LFGM3','LFGA3','LFTM','LFTA','LAst','LTO','LScore','WScore','DayNum']
df_w = df_detail[win_cols].copy()
df_w.columns = ['Season','TeamID','FGM','FGA','FGM3','FGA3','FTM','FTA','Ast','TO','Points','OppPoints','DayNum']
df_l = df_detail[lose_cols].copy()
df_l.columns = ['Season','TeamID','FGM','FGA','FGM3','FGA3','FTM','FTA','Ast','TO','Points','OppPoints','DayNum']
games = pd.concat([df_w, df_l], ignore_index=True)
games = games.sort_values(['Season','TeamID','DayNum']).reset_index(drop=True)
last10 = games.groupby(['Season','TeamID']).tail(10).copy()
l10_agg = last10.groupby(['Season','TeamID']).agg(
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
print(f'最近10场完成, 总列数: {len(w_summary.columns)}')

# ===== 8. 训练数据 =====
feat_cols = [
    'win_rate','avg_points','avg_opp_points','avg_point_diff',
    'Seed','conference_strength',
    'played_ncaa','recent_3year_ncaa_win_rate',
    'fg_pct','fg3_pct','ft_pct','ast_per_game','to_per_game',
    'last10_win_rate','last10_avg_points','last10_avg_opp_points',
    'last10_avg_point_diff','last10_fg_pct','last10_fg3_pct',
    'last10_ft_pct','last10_ast_per_game','last10_to_per_game'
]
feat_dict = {}
for _, row in w_summary.iterrows():
    key = (int(row['Season']), int(row['TeamID']))
    feat_dict[key] = row[feat_cols].values.astype(np.float32)

diff_indices = [0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
diff_names = ['win_rate_diff','point_diff_diff','seed_diff','conf_str_diff',
              'ncaa_cnt_diff','ncaa_win_rate_diff','fg_pct_diff','fg3_pct_diff',
              'ft_pct_diff','ast_diff','to_diff']

train_samples = []
for _, row in df_WNCAATourneyCompactResults.iterrows():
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
df_train = pd.DataFrame(train_samples, columns=t1_cols + t2_cols + diff_names + ['y'])
print(f'训练样本: {len(df_train)} 条, 特征: {len(df_train.columns)-1} 维')

# ===== 9. 训练 =====
X = df_train.drop('y', axis=1)
y = df_train['y']
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
auc_scores, models = [], []
for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    model = lgb.LGBMClassifier(
        n_estimators=500, learning_rate=0.03, max_depth=6, num_leaves=31,
        reg_alpha=0.5, reg_lambda=1.0, subsample=0.8, colsample_bytree=0.8,
        min_child_samples=20, random_state=42, verbosity=-1)
    model.fit(X.iloc[train_idx], y.iloc[train_idx],
              eval_set=[(X.iloc[val_idx], y.iloc[val_idx])],
              eval_metric='auc', callbacks=[lgb.early_stopping(30), lgb.log_evaluation(0)])
    auc = roc_auc_score(y.iloc[val_idx], model.predict_proba(X.iloc[val_idx])[:,1])
    auc_scores.append(auc)
    models.append(model)
    print(f'  Fold {fold+1}: AUC = {auc:.4f} (best iter: {model.best_iteration_})')
print(f'\n平均 AUC: {np.mean(auc_scores):.4f} ± {np.std(auc_scores):.4f}')

# ===== 10. 向量化预测 =====
def predict_vectorized(sub_df, feat_dict, models, feat_cols, diff_indices):
    ids = sub_df['ID'].str.split('_', expand=True)
    seasons = ids[0].astype(int).values
    team1s = ids[1].astype(int).values
    team2s = ids[2].astype(int).values
    n = len(sub_df)
    n_feat = len(feat_cols)
    f1 = np.zeros((n, n_feat), dtype=np.float32)
    f2 = np.zeros((n, n_feat), dtype=np.float32)
    has_both = np.ones(n, dtype=bool)
    for i in range(n):
        k1, k2 = (seasons[i], team1s[i]), (seasons[i], team2s[i])
        if k1 in feat_dict: f1[i] = feat_dict[k1]
        if k2 in feat_dict: f2[i] = feat_dict[k2]
        if k1 not in feat_dict and k2 not in feat_dict: has_both[i] = False
    diffs = f1[:, diff_indices] - f2[:, diff_indices]
    X_pred = np.concatenate([f1, f2, diffs], axis=1)
    preds = np.full(n, 0.5)
    if has_both.sum() > 0:
        X_valid = X_pred[has_both]
        preds[has_both] = np.mean([m.predict_proba(X_valid)[:,1] for m in models], axis=0)
    return preds

df_s1 = pd.read_csv(data_path+'SampleSubmissionStage1.csv')
df_s2 = pd.read_csv(data_path+'SampleSubmissionStage2.csv')

# 只对女子ID（TeamID >= 3100）预测
w_mask_s1 = df_s1['ID'].apply(lambda x: int(x.split('_')[1]) >= 3100)
w_mask_s2 = df_s2['ID'].apply(lambda x: int(x.split('_')[1]) >= 3100)

t0 = time.time()
print('\n预测女子 Stage1 ...')
w_pred1 = predict_vectorized(df_s1[w_mask_s1].copy(), feat_dict, models, feat_cols, diff_indices)
df_s1.loc[w_mask_s1, 'Pred'] = w_pred1
df_s1[['ID','Pred']].to_csv(out_path+'Submission_W_Stage1.csv', index=False)
print(f'女子 Stage1: {w_mask_s1.sum()} 条 [{w_pred1.min():.4f}, {w_pred1.max():.4f}] ({time.time()-t0:.1f}s)')

t0 = time.time()
print('预测女子 Stage2 ...')
w_pred2 = predict_vectorized(df_s2[w_mask_s2].copy(), feat_dict, models, feat_cols, diff_indices)
df_s2.loc[w_mask_s2, 'Pred'] = w_pred2
df_s2[['ID','Pred']].to_csv(out_path+'Submission_W_Stage2.csv', index=False)
print(f'女子 Stage2: {w_mask_s2.sum()} 条 [{w_pred2.min():.4f}, {w_pred2.max():.4f}] ({time.time()-t0:.1f}s)')

# ===== 11. 合并男子+女子 =====
print('\n合并最终提交...')
df_m1 = pd.read_csv(out_path+'Submission_M_Stage1.csv')
df_m2 = pd.read_csv(out_path+'Submission_M_Stage2.csv')
df_w1 = pd.read_csv(out_path+'Submission_W_Stage1.csv')
df_w2 = pd.read_csv(out_path+'Submission_W_Stage2.csv')

final1 = df_m1[['ID','Pred']].merge(df_w1[['ID','Pred']], on='ID', how='outer', suffixes=('_m','_w'))
final1['Pred'] = np.where(final1['Pred_m'] != 0.5, final1['Pred_m'], final1['Pred_w'])

final2 = df_m2[['ID','Pred']].merge(df_w2[['ID','Pred']], on='ID', how='outer', suffixes=('_m','_w'))
final2['Pred'] = np.where(final2['Pred_m'] != 0.5, final2['Pred_m'], final2['Pred_w'])

final1[['ID','Pred']].to_csv(out_path+'Final_Submission_Stage1.csv', index=False)
final2[['ID','Pred']].to_csv(out_path+'Final_Submission_Stage2.csv', index=False)
print(f'Final Stage1: {len(final1)} 行')
print(f'Final Stage2: {len(final2)} 行')
print('\n全部完成！')
