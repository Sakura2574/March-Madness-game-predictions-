"""男子比赛 - 向量化预测版本"""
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
df_MTeams = pd.read_csv(data_path+'MTeams.csv')
df_MNCAATourneySeeds = pd.read_csv(data_path+'MNCAATourneySeeds.csv')
df_MRegularSeasonCompactResults = pd.read_csv(data_path+'MRegularSeasonCompactResults.csv')
df_MNCAATourneyCompactResults = pd.read_csv(data_path+'MNCAATourneyCompactResults.csv')
df_MRegularSeasonDetailedResults = pd.read_csv(data_path+'MRegularSeasonDetailedResults.csv')
df_MMasseyOrdinals = pd.read_csv(data_path+'MMasseyOrdinals.csv')
df_MTeamCoaches = pd.read_csv(data_path+'MTeamCoaches.csv')
df_MTeamConferences = pd.read_csv(data_path+'MTeamConferences.csv')
df_SubmissionStage1 = pd.read_csv(data_path+'SampleSubmissionStage1.csv')
df_SubmissionStage2 = pd.read_csv(data_path+'SampleSubmissionStage2.csv')

df_summary9 = pd.read_csv(out_path+'Mteam_regular_season_summary9.csv')
df_summary9 = df_summary9[df_summary9['Season'] >= 2003].copy()
print(f'summary9: {len(df_summary9)} 行')

# ===== 2. summary10 详细技术统计 =====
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
print(f'summary10: {len(summary10.columns)} 列')

# ===== 3. summary11 最近10场（修复版） =====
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
print(f'summary11: {len(summary11.columns)} 列')

# ===== 4. summary12 排名 =====
df_rank = df_MMasseyOrdinals.copy()
df_rank_filtered = df_rank[df_rank['RankingDayNum'] > 50].copy()
df_rank_last = df_rank_filtered.sort_values('RankingDayNum').groupby(
    ['Season','TeamID','SystemName']).last().reset_index()
season_rank = df_rank_last.groupby(['Season','TeamID'])['OrdinalRank'].agg(season_avg_rank='mean').reset_index()
summary12 = summary11.merge(season_rank, on=['Season','TeamID'], how='left')
null_cnt = summary12['season_avg_rank'].isnull().sum()
summary12['season_avg_rank'] = summary12['season_avg_rank'].fillna(400)
print(f'summary12: {len(summary12.columns)} 列, 无排名: {null_cnt}')

# ===== 5. 训练数据 =====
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

df_tourney = df_MNCAATourneyCompactResults.copy()
train_samples = []
for _, row in df_tourney.iterrows():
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

# ===== 6. 训练 =====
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

# ===== 7. 向量化预测 =====
def predict_vectorized(sub_df, feat_dict, models, feat_cols, diff_indices):
    """向量化预测，避免逐行遍历"""
    # 解析ID
    ids = sub_df['ID'].str.split('_', expand=True)
    seasons = ids[0].astype(int).values
    team1s = ids[1].astype(int).values
    team2s = ids[2].astype(int).values
    n = len(sub_df)
    n_feat = len(feat_cols)

    # 构建特征矩阵
    f1 = np.zeros((n, n_feat), dtype=np.float32)
    f2 = np.zeros((n, n_feat), dtype=np.float32)
    has_both = np.ones(n, dtype=bool)

    for i in range(n):
        k1 = (seasons[i], team1s[i])
        k2 = (seasons[i], team2s[i])
        if k1 in feat_dict:
            f1[i] = feat_dict[k1]
        if k2 in feat_dict:
            f2[i] = feat_dict[k2]
        if k1 not in feat_dict and k2 not in feat_dict:
            has_both[i] = False

    # 差值特征
    diffs = f1[:, diff_indices] - f2[:, diff_indices]
    X_pred = np.concatenate([f1, f2, diffs], axis=1)

    # 多模型平均
    preds = np.zeros(n)
    preds[~has_both] = 0.5
    if has_both.sum() > 0:
        X_valid = X_pred[has_both]
        pred_vals = np.mean([m.predict_proba(X_valid)[:, 1] for m in models], axis=0)
        preds[has_both] = pred_vals
    return preds

t0 = time.time()
print('\n预测 Stage1 ...')
pred1 = predict_vectorized(df_SubmissionStage1, feat_dict, models, feat_cols, diff_indices)
df_SubmissionStage1['Pred'] = pred1
df_SubmissionStage1[['ID','Pred']].to_csv(out_path+'Submission_M_Stage1.csv', index=False)
print(f'Stage1 完成: {len(pred1)} 条 [{pred1.min():.4f}, {pred1.max():.4f}] ({time.time()-t0:.1f}s)')

t0 = time.time()
print('预测 Stage2 ...')
pred2 = predict_vectorized(df_SubmissionStage2, feat_dict, models, feat_cols, diff_indices)
df_SubmissionStage2['Pred'] = pred2
df_SubmissionStage2[['ID','Pred']].to_csv(out_path+'Submission_M_Stage2.csv', index=False)
print(f'Stage2 完成: {len(pred2)} 条 [{pred2.min():.4f}, {pred2.max():.4f}] ({time.time()-t0:.1f}s)')
print('\n男子预测全部完成！')
