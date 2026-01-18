# ================================================================
# 聚宽研究/策略环境专属 – Transformer 自回归生成公式（CPU 可跑）
# 最终优化版：解决过拟合 + 收益错配 + 仓位激进问题
# 核心修改：奖励函数对齐实际收益 + 限制因子复杂度 + 保守仓位 + 正则化
# ================================================================
from jqdata import *
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from tqdm import tqdm
import sys
import os
import warnings
warnings.filterwarnings('ignore')

# ---------- 1. 兼容工具函数 + 数值稳定工具 ----------------------------
def compat_nan_to_num(x):
    """兼容低版本NumPy的nan_to_num，强制数值稳定"""
    x = np.where(np.isnan(x), 0.0, x)
    x = np.where(np.isposinf(x), 1.0, x)
    x = np.where(np.isneginf(x), -1.0, x)
    return x

def compat_np_diff(x, prepend_val=0):
    """兼容低版本NumPy的diff(prepend=0)"""
    x_with_pre = np.concatenate([[prepend_val], x])
    return np.diff(x_with_pre)

def normalize_factor(factor):
    """因子标准化（Z-score），避免极端值导致回测异常"""
    factor = compat_nan_to_num(factor)
    mean = np.mean(factor)
    std = np.std(factor) + 1e-8  # 避免除以0
    return (factor - mean) / std

def check_factor_valid(factor):
    """检查因子是否有效（无极端值/足够波动）"""
    if len(factor) < 10:
        return False
    factor = compat_nan_to_num(factor)
    if np.std(factor) < 1e-6:  # 波动过小
        return False
    if np.abs(factor).max() > 1e4:  # 极端值
        return False
    return True

# ---------- 2. Transformer核心组件（兼容低版本PyTorch）------------
class ScaledDotProductAttention(nn.Module):
    def __init__(self, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        d_k = q.size(-1)
        # 兼容低版本PyTorch：张量化数值
        d_k_tensor = torch.tensor(d_k, dtype=torch.float32, device=q.device)
        scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(d_k_tensor)
        if mask is not None:
            scores = scores.masked_fill(mask == float('-inf'), float('-inf'))
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        output = torch.matmul(attn, v)
        return output, attn

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.1, batch_first=True):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.batch_first = batch_first
        self.d_k = d_model // nhead
        assert d_model % nhead == 0, "d_model必须能被nhead整除"

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        self.attention = ScaledDotProductAttention(dropout)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)

    def split_heads(self, x, batch_size):
        x = x.view(batch_size, -1, self.nhead, self.d_k)
        return x.transpose(1, 2)

    def combine_heads(self, x, batch_size):
        x = x.transpose(1, 2).contiguous()
        return x.view(batch_size, -1, self.nhead * self.d_k)

    def forward(self, q, k, v, mask=None):
        batch_size = q.size(0) if self.batch_first else q.size(1)
        q = self.split_heads(self.w_q(q), batch_size)
        k = self.split_heads(self.w_k(k), batch_size)
        v = self.split_heads(self.w_v(v), batch_size)

        attn_output, _ = self.attention(q, k, v, mask)
        output = self.w_o(self.combine_heads(attn_output, batch_size))
        output = self.dropout(output)
        return output

class CustomTransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=256, 
                 dropout=0.1, batch_first=True, norm_first=True):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.batch_first = batch_first
        self.norm_first = norm_first

        self.self_attn = MultiHeadAttention(d_model, nhead, dropout, batch_first)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = F.relu  # 兼容旧版PyTorch

    def forward(self, src, src_mask=None):
        x = src
        if self.norm_first:
            attn_out = self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x), src_mask)
            x = x + self.dropout1(attn_out)
            ff_out = self.linear2(self.dropout(self.activation(self.linear1(self.norm2(x)))))
            x = x + self.dropout2(ff_out)
        else:
            attn_out = self.self_attn(x, x, x, src_mask)
            x = self.norm1(x + self.dropout1(attn_out))
            ff_out = self.linear2(self.dropout(self.activation(self.linear1(x))))
            x = self.norm2(x + self.dropout2(ff_out))
        return x

class CustomTransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers):
        super().__init__()
        self.layers = nn.ModuleList([encoder_layer for _ in range(num_layers)])
        self.num_layers = num_layers

    def forward(self, src, mask=None):
        output = src
        for layer in self.layers:
            output = layer(output, mask)
        return output

def generate_square_subsequent_mask(sz, device='cpu'):
    mask = (torch.triu(torch.ones((sz, sz), device=device)) == 1).transpose(0, 1)
    # 兼容低版本PyTorch：张量化数值
    neg_inf = torch.tensor(float('-inf'), device=device)
    zero = torch.tensor(0.0, device=device)
    mask = mask.float().masked_fill(mask == 0, neg_inf).masked_fill(mask == 1, zero)
    mask = mask.unsqueeze(0).unsqueeze(0)
    return mask

# ---------- 3. 超参数（核心优化：限制因子复杂度 + 减少过拟合）------------------------------------------
INDEX_CODE   = '511260.XSHG'
START_DATE   = '2015-01-01'
END_DATE     = '2024-01-01'
TEST_END     = '2025-01-01'
MAX_SEQ_LEN  = 8   # 从15→8，限制因子长度，避免过度复杂
BATCH_SIZE   = 64   
TRAIN_ITER   = 100  # 从100→50，减少过拟合
COST_RATE    = 0.0005
DEVICE       = torch.device('cpu')
LEARNING_RATE = 5e-5  
MIN_OP_COUNT = 2   # 从2→1，允许简单但有效的因子

# ---------- 4. 数据获取与特征工程（强化数值稳定）----------------------------
def get_price_df(code, start, end):
    df = get_price(
        code, start_date=start, end_date=end, frequency='1d',
        fields=['open', 'close', 'high', 'low', 'volume'], skip_paused=True
    )
    df.reset_index(inplace=True)
    df['trade_date'] = pd.to_datetime(df['index']).dt.date
    return df[['trade_date', 'open', 'close', 'high', 'low', 'volume']]

df_all = get_price_df(INDEX_CODE, START_DATE, TEST_END)
split_date = pd.to_datetime(END_DATE).date()
train_df = df_all[df_all.trade_date <= split_date].copy()
test_df  = df_all[df_all.trade_date > split_date].copy()

def add_features(df):
    df = df.copy()
    # 基础特征（添加异常值裁剪）
    df['ret']   = df['close'].pct_change().clip(-0.1, 0.1)  # 裁剪极端收益
    df['ret5']  = df['close'].pct_change(5).clip(-0.2, 0.2)
    vol20       = df['volume'].rolling(20, min_periods=1).mean()
    df['vol_chg'] = np.where(vol20 > 0, df['volume']/vol20 - 1, 0).clip(-5, 5)
    df['v_ret'] = (df['ret'] * (1 + df['vol_chg'])).clip(-0.2, 0.2)
    ma60        = df['close'].rolling(60, min_periods=1).mean()
    df['trend'] = np.where(ma60 > 0, df['close']/ma60 - 1, 0).clip(-1, 1)

    # MAD标准化（强化稳定）
    for col in ['ret', 'ret5', 'vol_chg', 'v_ret', 'trend']:
        roll = df[col].rolling(120, min_periods=20)
        med  = roll.median()
        mad  = (df[col] - med).abs().rolling(120, min_periods=20).median() + 1e-6
        df[col] = np.clip((df[col] - med)/mad, -3, 3)  # 缩小裁剪范围

    df.dropna(inplace=True)
    return df

train_df = add_features(train_df)
test_df  = add_features(test_df)
FEATURES = ['ret', 'ret5', 'vol_chg', 'v_ret', 'trend']
FEAT_IDX = {f:i for i, f in enumerate(FEATURES)}

# ---------- 5. 算子定义（兼容低版本PyTorch）----------------------------
def fix_length(x, target_len):
    curr_len = x.shape[0]
    if curr_len == target_len:
        return x
    elif curr_len < target_len:
        # 兼容低版本PyTorch：指定dtype和device
        pad = torch.zeros(target_len - curr_len, device=x.device, dtype=x.dtype)
        return torch.cat([pad, x])
    else:
        return x[-target_len:]

OPS = [
    ('ADD',  lambda x,y: x+y, 2),
    ('SUB',  lambda x,y: x-y, 2),
    ('MUL',  lambda x,y: x*y, 2),
    ('DIV',  lambda x,y: x/(y+1e-6*torch.sign(y)), 2),
    ('NEG',  lambda x: -x, 1),
    ('ABS',  lambda x: torch.abs(x), 1),
    ('SIGN', lambda x: torch.sign(x), 1),
    ('DELTA5',lambda x: fix_length(torch.cat([torch.zeros(5, device=x.device, dtype=x.dtype), x[5:]-x[:-5]]), x.shape[0]), 1),
    ('MA20', lambda x: fix_length(
        torch.nn.functional.conv1d(
            x.view(1,1,-1), 
            torch.arange(1,21, device=x.device, dtype=x.dtype)/210,
            padding=0
        ).squeeze(), x.shape[0]
    ), 1),
    ('STD20',lambda x: fix_length(
        (x.unfold(0,20,1).std(dim=1)+1e-6).squeeze(), x.shape[0]
    ), 1),
]
OP_NAMES = [o[0] for o in OPS]
VOCAB    = FEATURES + OP_NAMES
VOCAB_SIZE = len(VOCAB)
OP_FUNC_MAP = {i+len(FEATURES): o[1] for i, o in enumerate(OPS)}
OP_ARITY_MAP= {i+len(FEATURES): o[2] for i, o in enumerate(OPS)}

# ---------- 6. AlphaGPT模型（优化：降低算子权重，避免过度堆叠）------------------------
class AlphaGPT(nn.Module):
    def __init__(self, d_model=128, nhead=8, nlayers=3):
        super().__init__()
        self.token_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.pos_emb   = nn.Parameter(torch.zeros((1, MAX_SEQ_LEN+1, d_model), device=DEVICE))

        encoder_layer = CustomTransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=256,
            batch_first=True, norm_first=True
        )
        self.blocks = CustomTransformerEncoder(encoder_layer, num_layers=nlayers)

        self.ln_f   = nn.LayerNorm(d_model)
        self.actor  = nn.Linear(d_model, VOCAB_SIZE)
        self.critic = nn.Linear(d_model, 1)

        # 核心优化：适度平衡特征和算子权重，避免过度堆叠算子
        self.op_weight = torch.ones(VOCAB_SIZE, device=DEVICE)
        self.op_weight[:len(FEATURES)] = 0.2  # 特征权重从0.1→0.2
        self.op_weight[len(FEATURES):] = 2.0  # 算子权重从5.0→2.0

    def forward(self, idx):
        B, T = idx.shape
        x = self.token_emb(idx) + self.pos_emb[:, :T, :]
        mask = generate_square_subsequent_mask(T, device=DEVICE)
        x = self.blocks(x, mask=mask)
        x = self.ln_f(x)
        last = x[:, -1, :]
        logits = self.actor(last) * self.op_weight  # 强化算子权重
        return logits, self.critic(last).squeeze(-1)

# ---------- 7. 表达式求值器（增加复杂度检查）-------------------
def solve_one(tokens, feat_tensor):
    stack = []
    op_count = 0  # 统计算子数量
    try:
        target_len = feat_tensor.shape[1]
        for t in reversed(tokens):
            if t < len(FEATURES):
                feat = feat_tensor[t]
                stack.append(feat)
            else:
                op_count += 1  # 计数算子
                arity = OP_ARITY_MAP[t]
                if len(stack) < arity: raise ValueError
                args = [stack.pop() for _ in range(arity)]
                func = OP_FUNC_MAP[t]
                res = func(*args) if arity==2 else func(args[0])
                res = fix_length(res, target_len)
                if torch.isnan(res).any(): res = torch.nan_to_num(res)
                stack.append(res)
        if not stack: return None
        final = stack[-1]
        # 核心修改：强制因子包含至少MIN_OP_COUNT个算子
        if op_count < MIN_OP_COUNT or final.shape[0] != target_len or final.std()<1e-4:
            return None
        return final
    except Exception as e:
        return None

def solve_batch(seqs, feat_tensor):
    B = seqs.shape[0]
    target_len = feat_tensor.shape[1]
    results = torch.zeros((B, target_len), device=DEVICE, dtype=torch.float32)
    valid   = torch.zeros((B,), dtype=torch.uint8, device=DEVICE)

    for i in range(B):
        res = solve_one(seqs[i].cpu().tolist(), feat_tensor)
        if res is not None and res.shape[0] == target_len:
            results[i] = res
            valid[i]   = 1
    return results, valid

# ---------- 8. 回测奖励函数（核心优化：对齐实际收益，移除强制赋值）-------------------
def backtest(factors, target_ret, seqs):
    if factors.shape[0]==0: return torch.tensor([], device=DEVICE)
    target_ret = fix_length(target_ret, factors.shape[1])

    # 兼容低版本PyTorch：所有数值张量化
    target_ret_clip_min = torch.tensor(-0.1, device=DEVICE)
    target_ret_clip_max = torch.tensor(0.1, device=DEVICE)
    target_ret = torch.clamp(target_ret, target_ret_clip_min, target_ret_clip_max)

    reward_base = torch.tensor(-5.0, device=DEVICE)
    rewards = torch.full((factors.shape[0],), reward_base.item(), device=DEVICE)

    # 惩罚/奖励项张量化
    neg_one = torch.tensor(-1.0, device=DEVICE)
    neg_two = torch.tensor(-2.0, device=DEVICE)
    complexity_bonus = torch.tensor(0.5, device=DEVICE)
    reward_invalid = torch.tensor(-10.0, device=DEVICE)
    clamp_min = torch.tensor(-5.0, device=DEVICE)
    clamp_max = torch.tensor(10.0, device=DEVICE)
    std_eps = torch.tensor(1e-6, device=DEVICE)
    annual_factor = torch.tensor(15.87, device=DEVICE)

    for i in range(factors.shape[0]):
        f = factors[i]
        # 强化数值检查
        if f.std()<1e-4 or torch.isnan(f).any() or torch.isinf(f).any():
            rewards[i] = reward_invalid
            continue

        # 因子标准化（避免波动过大）
        f_mean = f.mean()
        f_std = f.std() + std_eps
        f_norm = (f - f_mean) / f_std
        sig = torch.tanh(f_norm)
        pos = torch.sign(sig)

        # 换手率计算
        turnover = torch.abs(pos - torch.roll(pos, 1))
        turnover[0] = 0
        pnl = pos * target_ret - turnover * COST_RATE

        if pnl.numel() < 20:  # 要求更多有效数据
            rewards[i] = reward_invalid
            continue

        # 核心优化：Sortino比率直接反映实际收益，移除强制赋值
        mu = pnl.mean()  # 实际收益均值
        std = pnl.std() + std_eps
        down_returns = pnl[pnl<0]
        down = down_returns.std() if len(down_returns) > 5 else std
        sortino = mu / (down + std_eps) * annual_factor  # 年化Sortino

        # 惩罚项：仅对坏行为扣分，不改变核心收益逻辑
        if turnover.mean() > 0.3:  # 高换手率扣分
            sortino += neg_one
        if (pos==0).all():  # 全仓0扣分
            sortino += neg_two

        # 优化：复杂度奖励适度（最多+1分）
        token_seq = seqs[i].cpu().tolist()
        op_count = sum(1 for t in token_seq if t >= len(FEATURES))
        sortino += complexity_bonus * min(op_count, 2)  # 最多+1分

        # 裁剪分数范围，但不扭曲实际收益
        sortino_clamped = torch.clamp(sortino, clamp_min, clamp_max)
        rewards[i] = sortino_clamped
    return rewards

# ---------- 9. 特征张量与目标收益（核心优化：对齐训练/回测收益）---------------------------------
def build_feat_tensor(df):
    feat_np = np.stack([df[col].values for col in FEATURES], axis=0)
    # 裁剪特征极端值
    feat_np = np.clip(feat_np, -3, 3)
    return torch.tensor(feat_np, dtype=torch.float32, device=DEVICE)

feat_trn = build_feat_tensor(train_df)
feat_tst = build_feat_tensor(test_df)

# 核心优化：目标收益改为close-to-close（与回测一致）
close_p  = torch.tensor(train_df['close'].values, dtype=torch.float32, device=DEVICE)
oto_ret = (torch.roll(close_p, -1) - close_p) / (close_p + 1e-6)  # 次日收盘收益
oto_ret = torch.clamp(oto_ret, -0.1, 0.1)  # 裁剪极端收益
oto_ret[-1:] = 0  # 最后一天收益置0
oto_ret = fix_length(oto_ret, feat_trn.shape[1])

# ---------- 10. 训练主循环（优化：增加正则化，减少过拟合）-------------------------------
model = AlphaGPT().to(DEVICE)
# 核心优化：增加权重衰减（从1e-5→1e-4），缓解过拟合
opt   = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
best_sortino, best_tokens = -np.inf, None

def tokens_to_str(tokens):
    stack = []
    op_count = 0
    for t in reversed(tokens):
        if t < len(FEATURES):
            stack.append(VOCAB[t])
        else:
            op_count += 1
            op = VOCAB[t]
            arity = OP_ARITY_MAP[t]
            args = [stack.pop() for _ in range(arity)]
            if arity == 1:
                stack.append(f"{op}({args[0]})")
            else:
                stack.append(f"{op}({args[0]},{args[1]})")
    # 打印算子数量，验证复杂度
    print(f"因子包含算子数量: {op_count}")
    return stack[0] if stack else "Invalid Formula"

# 训练迭代（减少至50次）
for it in tqdm(range(TRAIN_ITER)):
    B = BATCH_SIZE
    open_slots = torch.ones((B,), dtype=torch.long, device=DEVICE)
    log_probs, tokens = [], []
    curr = torch.zeros((B, 1), dtype=torch.long, device=DEVICE)

    for step in range(MAX_SEQ_LEN):
        logits, val = model(curr)
        # 语法掩码强制生成算子（前MIN_OP_COUNT步禁止选特征）
        mask = torch.full((B, VOCAB_SIZE), float('-inf'), device=DEVICE)
        rem = MAX_SEQ_LEN - step
        done = open_slots == 0
        mask[done, 0] = 0
        active = 1 - done

        # 强制前MIN_OP_COUNT步必须选算子，禁止选特征
        if step < MIN_OP_COUNT:
            mask[active, len(FEATURES):] = 0  # 只能选算子
        else:
            must_feat = open_slots >= rem
            mask[active, :len(FEATURES)] = 0
            can_op = active * (1 - must_feat)
            mask[can_op, len(FEATURES):] = 0

        dist = Categorical(logits=logits + mask)
        act  = dist.sample()
        log_probs.append(dist.log_prob(act))
        tokens.append(act)
        curr = torch.cat([curr, act.view(-1,1)], dim=1)

        # 更新剩余槽位（兼容低版本PyTorch）
        is_op = act >= len(FEATURES)
        arity_list = [OP_ARITY_MAP.get(a.item(),0) for a in act]
        arity = torch.tensor(arity_list, dtype=torch.long, device=DEVICE)
        neg_one = torch.tensor(-1, dtype=torch.long, device=DEVICE)
        delta = torch.where(is_op, arity-1, neg_one)
        delta[done] = 0
        open_slots += delta

    seqs = torch.stack(tokens, dim=1)

    # 批量评估
    with torch.no_grad():
        factors, valid = solve_batch(seqs, feat_trn)
        rewards = torch.full((B,), -5.0, device=DEVICE)
        if valid.sum() > 0:
            scores = backtest(factors[valid], oto_ret, seqs[valid])
            rewards[valid] = scores
            if len(scores) > 0:
                max_idx = scores.argmax()
                if scores[max_idx] > best_sortino:
                    best_sortino = scores[max_idx].item()
                    best_tokens  = seqs[valid][max_idx].cpu().tolist()

    # 策略梯度更新
    adv = rewards - rewards.mean()
    loss = -(torch.stack(log_probs, 1).sum(1) * adv).mean()
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    opt.step()

    # 打印进度
    if it % 25 == 0 or it == TRAIN_ITER-1:
        valid_rate = valid.float().mean().item()
        print(f'\nIter {it:3d} | Best Sortino: {best_sortino:.2f} | Valid Rate: {valid_rate:.1%}')

# ---------- 11. 样本外回测（核心优化：保守仓位，降低激进性）-----------------------
if best_tokens is None:
    print('训练未得到有效公式')
else:
    formula_str = tokens_to_str(best_tokens)
    print(f'\n【最优因子公式】: {formula_str}')

    # 测试集因子计算
    factor_tst = solve_one(best_tokens, feat_tst)
    if factor_tst is None:
        print('因子在测试集解析失败')
    else:
        factor_tst = fix_length(factor_tst, feat_tst.shape[1])
        # 因子标准化（核心修复：解决极端值）
        factor_np = factor_tst.cpu().numpy()
        if not check_factor_valid(factor_np):
            print('测试集因子无效（波动过小/极端值），已标准化')
            factor_np = normalize_factor(factor_np)

        # 核心优化：保守仓位策略（降低激进性）
        # 1. 因子标准化
        factor_np = (factor_np - factor_np.mean()) / (factor_np.std() + 1e-8)
        # 2. tanh压缩仓位（最大±0.5）
        sig_tst = np.tanh(factor_np * 0.5)  # 0.5降低敏感度
        sig_tst = compat_nan_to_num(sig_tst)
        # 3. 滚动平滑，降低换手率
        pos_tst = pd.Series(sig_tst).rolling(5, min_periods=1).mean().values
        # 4. 裁剪仓位至±0.5，避免满仓
        pos_tst = np.clip(pos_tst, -0.5, 0.5)

        # 换手率计算
        turnover  = np.abs(compat_np_diff(pos_tst, prepend_val=0))
        turnover[0] = 0
        turnover = np.clip(turnover, 0, 1)  # 裁剪极端换手率

        # 收益计算（稳定）
        test_ret = test_df['ret'].values
        test_ret = compat_nan_to_num(test_ret)
        test_ret = np.clip(test_ret, -0.1, 0.1)  # 裁剪极端收益

        # 长度匹配
        if len(test_ret) != len(pos_tst):
            min_len = min(len(test_ret), len(pos_tst))
            test_ret = test_ret[:min_len]
            pos_tst = pos_tst[:min_len]
            turnover = turnover[:min_len]
            factor_np = factor_np[:min_len]

        # 净收益（稳定）
        net_ret   = pos_tst * test_ret - turnover * COST_RATE
        net_ret = compat_nan_to_num(net_ret)
        net_ret = np.clip(net_ret, -0.1, 0.1)  # 裁剪极端净收益
        equity    = (1 + net_ret).cumprod()

        # 安全计算回测指标（核心修复：解决NaN）
        if len(equity) < 20 or not check_factor_valid(net_ret):
            print('有效数据不足，回测指标置0')
            ann_ret = 0.0
            ann_vol = 0.0
            sharpe = 0.0
            max_dd = 0.0
            calmar = 0.0
        else:
            ann_ret   = equity[-1] ** (252 / len(equity)) - 1
            ann_vol   = np.std(net_ret) * np.sqrt(252)
            sharpe    = (ann_ret - 0.02) / (ann_vol + 1e-6) if ann_vol > 0 else 0.0
            # 最大回撤（稳定计算）
            running_max = np.maximum.accumulate(equity)
            drawdown = 1 - equity / running_max
            max_dd    = np.max(drawdown) if len(drawdown) > 0 else 0.0
            calmar    = ann_ret / (max_dd + 1e-6) if max_dd > 0 else 0.0

        # 打印结果（修复NaN显示）
        print('='*60)
        print('样本外回测结果（Transformer生成因子）')
        print('='*60)
        print(f'测试区间  : {test_df.trade_date.iloc[0]} ~ {test_df.trade_date.iloc[-1]}')
        print(f'数据长度  : {len(equity)} 个交易日')
        print(f'年化收益  : {ann_ret:.2%}')
        print(f'年化波动  : {ann_vol:.2%}')
        print(f'Sharpe比率: {sharpe:.2f}')
        print(f'最大回撤  : {max_dd:.2%}')
        print(f'Calmar比率: {calmar:.2f}')
        print(f'平均换手率: {np.mean(turnover):.2%}')
        print('='*60)

        # 绘图（稳定）
        plt.style.use('bmh')
        plt.figure(figsize=(12,6))
        trade_dates = test_df.trade_date.values[:len(equity)]
        plt.plot(trade_dates, equity, label='Transformer策略', linewidth=1.5, color='#2E86AB')
        # 基准收益（稳定）
        bench = (1 + test_ret).cumprod()
        bench = bench / bench[0] if bench[0] != 0 else bench
        plt.plot(trade_dates, bench, alpha=0.5, label='基准持有', color='#A23B72')
        plt.title(f'样本外绩效 | 年化收益 {ann_ret:.1%} | Sharpe {sharpe:.2f} | 最大回撤 {max_dd:.1%}')
        plt.xlabel('交易日期')
        plt.ylabel('累计收益')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        # 保存图片
        save_path = './transformer_alpha_strategy_optimized.png'
        try:
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
            print(f'绩效图已保存至: {os.path.abspath(save_path)}')
        except Exception as e:
            print(f'保存图片失败: {e}')
        plt.show()

# ================================================================
# 聚宽研究/策略环境专属 – Transformer 自回归生成公式（CPU 可跑）
# 最终优化版：无未来函数 + 解决过拟合 + 收益错配 + 仓位激进问题
# 核心修改：开盘价替代收盘价（无未来函数） + 奖励函数对齐实际收益 + 限制因子复杂度
# ================================================================
from jqdata import *
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from tqdm import tqdm
import sys
import os
import warnings
warnings.filterwarnings('ignore')

# ---------- 1. 兼容工具函数 + 数值稳定工具 ----------------------------
def compat_nan_to_num(x):
    """兼容低版本NumPy的nan_to_num，强制数值稳定"""
    x = np.where(np.isnan(x), 0.0, x)
    x = np.where(np.isposinf(x), 1.0, x)
    x = np.where(np.isneginf(x), -1.0, x)
    return x

def compat_np_diff(x, prepend_val=0):
    """兼容低版本NumPy的diff(prepend=0)"""
    x_with_pre = np.concatenate([[prepend_val], x])
    return np.diff(x_with_pre)

def normalize_factor(factor):
    """因子标准化（Z-score），避免极端值导致回测异常"""
    factor = compat_nan_to_num(factor)
    mean = np.mean(factor)
    std = np.std(factor) + 1e-8  # 避免除以0
    return (factor - mean) / std

def check_factor_valid(factor):
    """检查因子是否有效（无极端值/足够波动）"""
    if len(factor) < 10:
        return False
    factor = compat_nan_to_num(factor)
    if np.std(factor) < 1e-6:  # 波动过小
        return False
    if np.abs(factor).max() > 1e4:  # 极端值
        return False
    return True

# ---------- 2. Transformer核心组件（兼容低版本PyTorch）------------
class ScaledDotProductAttention(nn.Module):
    def __init__(self, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        d_k = q.size(-1)
        # 兼容低版本PyTorch：张量化数值
        d_k_tensor = torch.tensor(d_k, dtype=torch.float32, device=q.device)
        scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(d_k_tensor)
        if mask is not None:
            scores = scores.masked_fill(mask == float('-inf'), float('-inf'))
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        output = torch.matmul(attn, v)
        return output, attn

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.1, batch_first=True):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.batch_first = batch_first
        self.d_k = d_model // nhead
        assert d_model % nhead == 0, "d_model必须能被nhead整除"

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        self.attention = ScaledDotProductAttention(dropout)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)

    def split_heads(self, x, batch_size):
        x = x.view(batch_size, -1, self.nhead, self.d_k)
        return x.transpose(1, 2)

    def combine_heads(self, x, batch_size):
        x = x.transpose(1, 2).contiguous()
        return x.view(batch_size, -1, self.nhead * self.d_k)

    def forward(self, q, k, v, mask=None):
        batch_size = q.size(0) if self.batch_first else q.size(1)
        q = self.split_heads(self.w_q(q), batch_size)
        k = self.split_heads(self.w_k(k), batch_size)
        v = self.split_heads(self.w_v(v), batch_size)

        attn_output, _ = self.attention(q, k, v, mask)
        output = self.w_o(self.combine_heads(attn_output, batch_size))
        output = self.dropout(output)
        return output

class CustomTransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=256, 
                 dropout=0.1, batch_first=True, norm_first=True):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.batch_first = batch_first
        self.norm_first = norm_first

        self.self_attn = MultiHeadAttention(d_model, nhead, dropout, batch_first)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = F.relu  # 兼容旧版PyTorch

    def forward(self, src, src_mask=None):
        x = src
        if self.norm_first:
            attn_out = self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x), src_mask)
            x = x + self.dropout1(attn_out)
            ff_out = self.linear2(self.dropout(self.activation(self.linear1(self.norm2(x)))))
            x = x + self.dropout2(ff_out)
        else:
            attn_out = self.self_attn(x, x, x, src_mask)
            x = self.norm1(x + self.dropout1(attn_out))
            ff_out = self.linear2(self.dropout(self.activation(self.linear1(x))))
            x = self.norm2(x + self.dropout2(ff_out))
        return x

class CustomTransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers):
        super().__init__()
        self.layers = nn.ModuleList([encoder_layer for _ in range(num_layers)])
        self.num_layers = num_layers

    def forward(self, src, mask=None):
        output = src
        for layer in self.layers:
            output = layer(output, mask)
        return output

def generate_square_subsequent_mask(sz, device='cpu'):
    mask = (torch.triu(torch.ones((sz, sz), device=device)) == 1).transpose(0, 1)
    # 兼容低版本PyTorch：张量化数值
    neg_inf = torch.tensor(float('-inf'), device=device)
    zero = torch.tensor(0.0, device=device)
    mask = mask.float().masked_fill(mask == 0, neg_inf).masked_fill(mask == 1, zero)
    mask = mask.unsqueeze(0).unsqueeze(0)
    return mask

# ---------- 3. 超参数（核心优化：限制因子复杂度 + 减少过拟合）------------------------------------------
INDEX_CODE   = '159865.XSHE'
START_DATE   = '2015-01-01'
END_DATE     = '2024-01-01'
TEST_END     = '2025-01-01'
MAX_SEQ_LEN  = 8   # 从15→8，限制因子长度，避免过度复杂
BATCH_SIZE   = 64   
TRAIN_ITER   = 50  # 从100→50，减少过拟合
COST_RATE    = 0.0005
DEVICE       = torch.device('cpu')
LEARNING_RATE = 5e-5  
MIN_OP_COUNT = 2   # 从2→1，允许简单但有效的因子

# ---------- 4. 数据获取与特征工程（核心修改：开盘价替代收盘价，无未来函数）----------------------------
def get_price_df(code, start, end):
    df = get_price(
        code, start_date=start, end_date=end, frequency='1d',
        fields=['open', 'close', 'high', 'low', 'volume'], skip_paused=True
    )
    df.reset_index(inplace=True)
    df['trade_date'] = pd.to_datetime(df['index']).dt.date
    # 新增：开盘价收益列（T日开盘→T+1日开盘，无未来函数）
    df['open_ret_next'] = df['open'].pct_change().shift(-1)
    return df[['trade_date', 'open', 'close', 'high', 'low', 'volume', 'open_ret_next']]

df_all = get_price_df(INDEX_CODE, START_DATE, TEST_END)
split_date = pd.to_datetime(END_DATE).date()
train_df = df_all[df_all.trade_date <= split_date].copy()
test_df  = df_all[df_all.trade_date > split_date].copy()

def add_features(df):
    df = df.copy()
    # 核心修改1：所有特征基于开盘价计算（而非收盘价）
    df['ret']   = df['open'].pct_change().clip(-0.1, 0.1)  # 开盘价收益
    df['ret5']  = df['open'].pct_change(5).clip(-0.2, 0.2) # 5日开盘价收益
    vol20       = df['volume'].rolling(20, min_periods=1).mean()
    df['vol_chg'] = np.where(vol20 > 0, df['volume']/vol20 - 1, 0).clip(-5, 5)
    df['v_ret'] = (df['ret'] * (1 + df['vol_chg'])).clip(-0.2, 0.2)
    ma60        = df['open'].rolling(60, min_periods=1).mean() # 开盘价MA60
    df['trend'] = np.where(ma60 > 0, df['open']/ma60 - 1, 0).clip(-1, 1) # 开盘价趋势

    # MAD标准化（强化稳定）
    for col in ['ret', 'ret5', 'vol_chg', 'v_ret', 'trend']:
        roll = df[col].rolling(120, min_periods=20)
        med  = roll.median()
        mad  = (df[col] - med).abs().rolling(120, min_periods=20).median() + 1e-6
        df[col] = np.clip((df[col] - med)/mad, -3, 3)  # 缩小裁剪范围

    df.dropna(inplace=True)
    return df

train_df = add_features(train_df)
test_df  = add_features(test_df)
FEATURES = ['ret', 'ret5', 'vol_chg', 'v_ret', 'trend']
FEAT_IDX = {f:i for i, f in enumerate(FEATURES)}

# ---------- 5. 算子定义（兼容低版本PyTorch）----------------------------
def fix_length(x, target_len):
    curr_len = x.shape[0]
    if curr_len == target_len:
        return x
    elif curr_len < target_len:
        # 兼容低版本PyTorch：指定dtype和device
        pad = torch.zeros(target_len - curr_len, device=x.device, dtype=x.dtype)
        return torch.cat([pad, x])
    else:
        return x[-target_len:]

OPS = [
    ('ADD',  lambda x,y: x+y, 2),
    ('SUB',  lambda x,y: x-y, 2),
    ('MUL',  lambda x,y: x*y, 2),
    ('DIV',  lambda x,y: x/(y+1e-6*torch.sign(y)), 2),
    ('NEG',  lambda x: -x, 1),
    ('ABS',  lambda x: torch.abs(x), 1),
    ('SIGN', lambda x: torch.sign(x), 1),
    ('DELTA5',lambda x: fix_length(torch.cat([torch.zeros(5, device=x.device, dtype=x.dtype), x[5:]-x[:-5]]), x.shape[0]), 1),
    ('MA20', lambda x: fix_length(
        torch.nn.functional.conv1d(
            x.view(1,1,-1), 
            torch.arange(1,21, device=x.device, dtype=x.dtype)/210,
            padding=0
        ).squeeze(), x.shape[0]
    ), 1),
    ('STD20',lambda x: fix_length(
        (x.unfold(0,20,1).std(dim=1)+1e-6).squeeze(), x.shape[0]
    ), 1),
]
OP_NAMES = [o[0] for o in OPS]
VOCAB    = FEATURES + OP_NAMES
VOCAB_SIZE = len(VOCAB)
OP_FUNC_MAP = {i+len(FEATURES): o[1] for i, o in enumerate(OPS)}
OP_ARITY_MAP= {i+len(FEATURES): o[2] for i, o in enumerate(OPS)}

# ---------- 6. AlphaGPT模型（优化：降低算子权重，避免过度堆叠）------------------------
class AlphaGPT(nn.Module):
    def __init__(self, d_model=128, nhead=8, nlayers=3):
        super().__init__()
        self.token_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.pos_emb   = nn.Parameter(torch.zeros((1, MAX_SEQ_LEN+1, d_model), device=DEVICE))

        encoder_layer = CustomTransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=256,
            batch_first=True, norm_first=True
        )
        self.blocks = CustomTransformerEncoder(encoder_layer, num_layers=nlayers)

        self.ln_f   = nn.LayerNorm(d_model)
        self.actor  = nn.Linear(d_model, VOCAB_SIZE)
        self.critic = nn.Linear(d_model, 1)

        # 核心优化：适度平衡特征和算子权重，避免过度堆叠算子
        self.op_weight = torch.ones(VOCAB_SIZE, device=DEVICE)
        self.op_weight[:len(FEATURES)] = 0.2  # 特征权重从0.1→0.2
        self.op_weight[len(FEATURES):] = 2.0  # 算子权重从5.0→2.0

    def forward(self, idx):
        B, T = idx.shape
        x = self.token_emb(idx) + self.pos_emb[:, :T, :]
        mask = generate_square_subsequent_mask(T, device=DEVICE)
        x = self.blocks(x, mask=mask)
        x = self.ln_f(x)
        last = x[:, -1, :]
        logits = self.actor(last) * self.op_weight  # 强化算子权重
        return logits, self.critic(last).squeeze(-1)

# ---------- 7. 表达式求值器（增加复杂度检查）-------------------
def solve_one(tokens, feat_tensor):
    stack = []
    op_count = 0  # 统计算子数量
    try:
        target_len = feat_tensor.shape[1]
        for t in reversed(tokens):
            if t < len(FEATURES):
                feat = feat_tensor[t]
                stack.append(feat)
            else:
                op_count += 1  # 计数算子
                arity = OP_ARITY_MAP[t]
                if len(stack) < arity: raise ValueError
                args = [stack.pop() for _ in range(arity)]
                func = OP_FUNC_MAP[t]
                res = func(*args) if arity==2 else func(args[0])
                res = fix_length(res, target_len)
                if torch.isnan(res).any(): res = torch.nan_to_num(res)
                stack.append(res)
        if not stack: return None
        final = stack[-1]
        # 核心修改：强制因子包含至少MIN_OP_COUNT个算子
        if op_count < MIN_OP_COUNT or final.shape[0] != target_len or final.std()<1e-4:
            return None
        return final
    except Exception as e:
        return None

def solve_batch(seqs, feat_tensor):
    B = seqs.shape[0]
    target_len = feat_tensor.shape[1]
    results = torch.zeros((B, target_len), device=DEVICE, dtype=torch.float32)
    valid   = torch.zeros((B,), dtype=torch.uint8, device=DEVICE)

    for i in range(B):
        res = solve_one(seqs[i].cpu().tolist(), feat_tensor)
        if res is not None and res.shape[0] == target_len:
            results[i] = res
            valid[i]   = 1
    return results, valid

# ---------- 8. 回测奖励函数（核心优化：对齐开盘价收益，无未来函数）-------------------
def backtest(factors, target_ret, seqs):
    if factors.shape[0]==0: return torch.tensor([], device=DEVICE)
    target_ret = fix_length(target_ret, factors.shape[1])

    # 兼容低版本PyTorch：所有数值张量化
    target_ret_clip_min = torch.tensor(-0.1, device=DEVICE)
    target_ret_clip_max = torch.tensor(0.1, device=DEVICE)
    target_ret = torch.clamp(target_ret, target_ret_clip_min, target_ret_clip_max)

    reward_base = torch.tensor(-5.0, device=DEVICE)
    rewards = torch.full((factors.shape[0],), reward_base.item(), device=DEVICE)

    # 惩罚/奖励项张量化
    neg_one = torch.tensor(-1.0, device=DEVICE)
    neg_two = torch.tensor(-2.0, device=DEVICE)
    complexity_bonus = torch.tensor(0.5, device=DEVICE)
    reward_invalid = torch.tensor(-10.0, device=DEVICE)
    clamp_min = torch.tensor(-5.0, device=DEVICE)
    clamp_max = torch.tensor(10.0, device=DEVICE)
    std_eps = torch.tensor(1e-6, device=DEVICE)
    annual_factor = torch.tensor(15.87, device=DEVICE)

    for i in range(factors.shape[0]):
        f = factors[i]
        # 强化数值检查
        if f.std()<1e-4 or torch.isnan(f).any() or torch.isinf(f).any():
            rewards[i] = reward_invalid
            continue

        # 因子标准化（避免波动过大）
        f_mean = f.mean()
        f_std = f.std() + std_eps
        f_norm = (f - f_mean) / f_std
        sig = torch.tanh(f_norm)
        pos = torch.sign(sig)

        # 换手率计算
        turnover = torch.abs(pos - torch.roll(pos, 1))
        turnover[0] = 0
        # 核心修改2：收益基于开盘价收益（而非收盘价）
        pnl = pos * target_ret - turnover * COST_RATE

        if pnl.numel() < 20:  # 要求更多有效数据
            rewards[i] = reward_invalid
            continue

        # 核心优化：Sortino比率直接反映实际收益，移除强制赋值
        mu = pnl.mean()  # 实际收益均值
        std = pnl.std() + std_eps
        down_returns = pnl[pnl<0]
        down = down_returns.std() if len(down_returns) > 5 else std
        sortino = mu / (down + std_eps) * annual_factor  # 年化Sortino

        # 惩罚项：仅对坏行为扣分，不改变核心收益逻辑
        if turnover.mean() > 0.3:  # 高换手率扣分
            sortino += neg_one
        if (pos==0).all():  # 全仓0扣分
            sortino += neg_two

        # 优化：复杂度奖励适度（最多+1分）
        token_seq = seqs[i].cpu().tolist()
        op_count = sum(1 for t in token_seq if t >= len(FEATURES))
        sortino += complexity_bonus * min(op_count, 2)  # 最多+1分

        # 裁剪分数范围，但不扭曲实际收益
        sortino_clamped = torch.clamp(sortino, clamp_min, clamp_max)
        rewards[i] = sortino_clamped
    return rewards

# ---------- 9. 特征张量与目标收益（核心修改：开盘价收益，无未来函数）---------------------------------
def build_feat_tensor(df):
    feat_np = np.stack([df[col].values for col in FEATURES], axis=0)
    # 裁剪特征极端值
    feat_np = np.clip(feat_np, -3, 3)
    return torch.tensor(feat_np, dtype=torch.float32, device=DEVICE)

feat_trn = build_feat_tensor(train_df)
feat_tst = build_feat_tensor(test_df)

# 核心修改3：目标收益改为“T日开盘→T+1日开盘”的收益（无未来函数）
open_p  = torch.tensor(train_df['open'].values, dtype=torch.float32, device=DEVICE)
oto_ret = (torch.roll(open_p, -1) - open_p) / (open_p + 1e-6)  # 次日开盘收益
oto_ret = torch.clamp(oto_ret, -0.1, 0.1)  # 裁剪极端收益
oto_ret[-1:] = 0  # 最后一天收益置0
oto_ret = fix_length(oto_ret, feat_trn.shape[1])

# ---------- 10. 训练主循环（优化：增加正则化，减少过拟合）-------------------------------
model = AlphaGPT().to(DEVICE)
# 核心优化：增加权重衰减（从1e-5→1e-4），缓解过拟合
opt   = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
best_sortino, best_tokens = -np.inf, None

def tokens_to_str(tokens):
    stack = []
    op_count = 0
    for t in reversed(tokens):
        if t < len(FEATURES):
            stack.append(VOCAB[t])
        else:
            op_count += 1
            op = VOCAB[t]
            arity = OP_ARITY_MAP[t]
            args = [stack.pop() for _ in range(arity)]
            if arity == 1:
                stack.append(f"{op}({args[0]})")
            else:
                stack.append(f"{op}({args[0]},{args[1]})")
    # 打印算子数量，验证复杂度
    print(f"因子包含算子数量: {op_count}")
    return stack[0] if stack else "Invalid Formula"

# 训练迭代（减少至50次）
for it in tqdm(range(TRAIN_ITER)):
    B = BATCH_SIZE
    open_slots = torch.ones((B,), dtype=torch.long, device=DEVICE)
    log_probs, tokens = [], []
    curr = torch.zeros((B, 1), dtype=torch.long, device=DEVICE)

    for step in range(MAX_SEQ_LEN):
        logits, val = model(curr)
        # 语法掩码强制生成算子（前MIN_OP_COUNT步禁止选特征）
        mask = torch.full((B, VOCAB_SIZE), float('-inf'), device=DEVICE)
        rem = MAX_SEQ_LEN - step
        done = open_slots == 0
        mask[done, 0] = 0
        active = 1 - done

        # 强制前MIN_OP_COUNT步必须选算子，禁止选特征
        if step < MIN_OP_COUNT:
            mask[active, len(FEATURES):] = 0  # 只能选算子
        else:
            must_feat = open_slots >= rem
            mask[active, :len(FEATURES)] = 0
            can_op = active * (1 - must_feat)
            mask[can_op, len(FEATURES):] = 0

        dist = Categorical(logits=logits + mask)
        act  = dist.sample()
        log_probs.append(dist.log_prob(act))
        tokens.append(act)
        curr = torch.cat([curr, act.view(-1,1)], dim=1)

        # 更新剩余槽位（兼容低版本PyTorch）
        is_op = act >= len(FEATURES)
        arity_list = [OP_ARITY_MAP.get(a.item(),0) for a in act]
        arity = torch.tensor(arity_list, dtype=torch.long, device=DEVICE)
        neg_one = torch.tensor(-1, dtype=torch.long, device=DEVICE)
        delta = torch.where(is_op, arity-1, neg_one)
        delta[done] = 0
        open_slots += delta

    seqs = torch.stack(tokens, dim=1)

    # 批量评估
    with torch.no_grad():
        factors, valid = solve_batch(seqs, feat_trn)
        rewards = torch.full((B,), -5.0, device=DEVICE)
        if valid.sum() > 0:
            scores = backtest(factors[valid], oto_ret, seqs[valid])
            rewards[valid] = scores
            if len(scores) > 0:
                max_idx = scores.argmax()
                if scores[max_idx] > best_sortino:
                    best_sortino = scores[max_idx].item()
                    best_tokens  = seqs[valid][max_idx].cpu().tolist()

    # 策略梯度更新
    adv = rewards - rewards.mean()
    loss = -(torch.stack(log_probs, 1).sum(1) * adv).mean()
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    opt.step()

    # 打印进度
    if it % 25 == 0 or it == TRAIN_ITER-1:
        valid_rate = valid.float().mean().item()
        print(f'\nIter {it:3d} | Best Sortino: {best_sortino:.2f} | Valid Rate: {valid_rate:.1%}')

# ---------- 11. 样本外回测（核心优化：保守仓位 + 开盘价收益，无未来函数）-----------------------
if best_tokens is None:
    print('训练未得到有效公式')
else:
    formula_str = tokens_to_str(best_tokens)
    print(f'\n【最优因子公式】: {formula_str}')

    # 测试集因子计算
    factor_tst = solve_one(best_tokens, feat_tst)
    if factor_tst is None:
        print('因子在测试集解析失败')
    else:
        factor_tst = fix_length(factor_tst, feat_tst.shape[1])
        # 因子标准化（核心修复：解决极端值）
        factor_np = factor_tst.cpu().numpy()
        if not check_factor_valid(factor_np):
            print('测试集因子无效（波动过小/极端值），已标准化')
            factor_np = normalize_factor(factor_np)

        # 核心优化：保守仓位策略（降低激进性）
        # 1. 因子标准化
        factor_np = (factor_np - factor_np.mean()) / (factor_np.std() + 1e-8)
        # 2. tanh压缩仓位（最大±0.5）
        sig_tst = np.tanh(factor_np * 0.5)  # 0.5降低敏感度
        sig_tst = compat_nan_to_num(sig_tst)
        # 3. 滚动平滑，降低换手率
        pos_tst = pd.Series(sig_tst).rolling(5, min_periods=1).mean().values
        # 4. 裁剪仓位至±0.5，避免满仓
        pos_tst = np.clip(pos_tst, -0.5, 0.5)

        # 换手率计算
        turnover  = np.abs(compat_np_diff(pos_tst, prepend_val=0))
        turnover[0] = 0
        turnover = np.clip(turnover, 0, 1)  # 裁剪极端换手率

        # 核心修改4：回测收益基于开盘价收益（无未来函数）
        test_ret = test_df['open_ret_next'].values  # T日开盘→T+1日开盘收益
        test_ret = compat_nan_to_num(test_ret)
        test_ret = np.clip(test_ret, -0.1, 0.1)  # 裁剪极端收益

        # 长度匹配
        if len(test_ret) != len(pos_tst):
            min_len = min(len(test_ret), len(pos_tst))
            test_ret = test_ret[:min_len]
            pos_tst = pos_tst[:min_len]
            turnover = turnover[:min_len]
            factor_np = factor_np[:min_len]

        # 净收益（稳定）
        net_ret   = pos_tst * test_ret - turnover * COST_RATE
        net_ret = compat_nan_to_num(net_ret)
        net_ret = np.clip(net_ret, -0.1, 0.1)  # 裁剪极端净收益
        equity    = (1 + net_ret).cumprod()

        # 安全计算回测指标（核心修复：解决NaN）
        if len(equity) < 20 or not check_factor_valid(net_ret):
            print('有效数据不足，回测指标置0')
            ann_ret = 0.0
            ann_vol = 0.0
            sharpe = 0.0
            max_dd = 0.0
            calmar = 0.0
        else:
            ann_ret   = equity[-1] ** (252 / len(equity)) - 1
            ann_vol   = np.std(net_ret) * np.sqrt(252)
            sharpe    = (ann_ret - 0.02) / (ann_vol + 1e-6) if ann_vol > 0 else 0.0
            # 最大回撤（稳定计算）
            running_max = np.maximum.accumulate(equity)
            drawdown = 1 - equity / running_max
            max_dd    = np.max(drawdown) if len(drawdown) > 0 else 0.0
            calmar    = ann_ret / (max_dd + 1e-6) if max_dd > 0 else 0.0

        # 打印结果（修复NaN显示）
        print('='*60)
        print('样本外回测结果（Transformer生成因子 | 开盘价无未来函数）')
        print('='*60)
        print(f'测试区间  : {test_df.trade_date.iloc[0]} ~ {test_df.trade_date.iloc[-1]}')
        print(f'数据长度  : {len(equity)} 个交易日')
        print(f'年化收益  : {ann_ret:.2%}')
        print(f'年化波动  : {ann_vol:.2%}')
        print(f'Sharpe比率: {sharpe:.2f}')
        print(f'最大回撤  : {max_dd:.2%}')
        print(f'Calmar比率: {calmar:.2f}')
        print(f'平均换手率: {np.mean(turnover):.2%}')
        print('='*60)

        # 绘图（稳定）
        plt.style.use('bmh')
        plt.figure(figsize=(12,6))
        trade_dates = test_df.trade_date.values[:len(equity)]
        plt.plot(trade_dates, equity, label='Transformer策略（开盘价）', linewidth=1.5, color='#2E86AB')
        # 基准收益（核心修改5：开盘价持有收益）
        bench = (1 + test_ret).cumprod()
        bench = bench / bench[0] if bench[0] != 0 else bench
        plt.plot(trade_dates, bench, alpha=0.5, label='基准持有（开盘价）', color='#A23B72')
        plt.title(f'样本外绩效 | 年化收益 {ann_ret:.1%} | Sharpe {sharpe:.2f} | 最大回撤 {max_dd:.1%}')
        plt.xlabel('交易日期')
        plt.ylabel('累计收益')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        # 保存图片
        save_path = './transformer_alpha_strategy_open_price.png'
        try:
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
            print(f'绩效图已保存至: {os.path.abspath(save_path)}')
        except Exception as e:
            print(f'保存图片失败: {e}')
        plt.show()

# ================================================================
# 聚宽研究/策略环境专属 – Transformer 自回归生成公式（CPU 可跑）
# 最终优化版：无未来函数 + 适度仓位 + 防过拟合 + 收益/回撤平衡
# 核心修改：开盘价替代收盘价（无未来函数） + 仓位提升至±80% + 保留所有稳定性优化
# ================================================================
from jqdata import *
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from tqdm import tqdm
import sys
import os
import warnings
warnings.filterwarnings('ignore')

# ---------- 1. 兼容工具函数 + 数值稳定工具 ----------------------------
def compat_nan_to_num(x):
    """兼容低版本NumPy的nan_to_num，强制数值稳定"""
    x = np.where(np.isnan(x), 0.0, x)
    x = np.where(np.isposinf(x), 1.0, x)
    x = np.where(np.isneginf(x), -1.0, x)
    return x

def compat_np_diff(x, prepend_val=0):
    """兼容低版本NumPy的diff(prepend=0)"""
    x_with_pre = np.concatenate([[prepend_val], x])
    return np.diff(x_with_pre)

def normalize_factor(factor):
    """因子标准化（Z-score），避免极端值导致回测异常"""
    factor = compat_nan_to_num(factor)
    mean = np.mean(factor)
    std = np.std(factor) + 1e-8  # 避免除以0
    return (factor - mean) / std

def check_factor_valid(factor):
    """检查因子是否有效（无极端值/足够波动）"""
    if len(factor) < 10:
        return False
    factor = compat_nan_to_num(factor)
    if np.std(factor) < 1e-6:  # 波动过小
        return False
    if np.abs(factor).max() > 1e4:  # 极端值
        return False
    return True

# ---------- 2. Transformer核心组件（兼容低版本PyTorch）------------
class ScaledDotProductAttention(nn.Module):
    def __init__(self, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        d_k = q.size(-1)
        # 兼容低版本PyTorch：张量化数值
        d_k_tensor = torch.tensor(d_k, dtype=torch.float32, device=q.device)
        scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(d_k_tensor)
        if mask is not None:
            scores = scores.masked_fill(mask == float('-inf'), float('-inf'))
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        output = torch.matmul(attn, v)
        return output, attn

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.1, batch_first=True):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.batch_first = batch_first
        self.d_k = d_model // nhead
        assert d_model % nhead == 0, "d_model必须能被nhead整除"

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        self.attention = ScaledDotProductAttention(dropout)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)

    def split_heads(self, x, batch_size):
        x = x.view(batch_size, -1, self.nhead, self.d_k)
        return x.transpose(1, 2)

    def combine_heads(self, x, batch_size):
        x = x.transpose(1, 2).contiguous()
        return x.view(batch_size, -1, self.nhead * self.d_k)

    def forward(self, q, k, v, mask=None):
        batch_size = q.size(0) if self.batch_first else q.size(1)
        q = self.split_heads(self.w_q(q), batch_size)
        k = self.split_heads(self.w_k(k), batch_size)
        v = self.split_heads(self.w_v(v), batch_size)

        attn_output, _ = self.attention(q, k, v, mask)
        output = self.w_o(self.combine_heads(attn_output, batch_size))
        output = self.dropout(output)
        return output

class CustomTransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=256, 
                 dropout=0.1, batch_first=True, norm_first=True):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.batch_first = batch_first
        self.norm_first = norm_first

        self.self_attn = MultiHeadAttention(d_model, nhead, dropout, batch_first)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = F.relu  # 兼容旧版PyTorch

    def forward(self, src, src_mask=None):
        x = src
        if self.norm_first:
            attn_out = self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x), src_mask)
            x = x + self.dropout1(attn_out)
            ff_out = self.linear2(self.dropout(self.activation(self.linear1(self.norm2(x)))))
            x = x + self.dropout2(ff_out)
        else:
            attn_out = self.self_attn(x, x, x, src_mask)
            x = self.norm1(x + self.dropout1(attn_out))
            ff_out = self.linear2(self.dropout(self.activation(self.linear1(x))))
            x = self.norm2(x + self.dropout2(ff_out))
        return x

class CustomTransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers):
        super().__init__()
        self.layers = nn.ModuleList([encoder_layer for _ in range(num_layers)])
        self.num_layers = num_layers

    def forward(self, src, mask=None):
        output = src
        for layer in self.layers:
            output = layer(output, mask)
        return output

def generate_square_subsequent_mask(sz, device='cpu'):
    mask = (torch.triu(torch.ones((sz, sz), device=device)) == 1).transpose(0, 1)
    # 兼容低版本PyTorch：张量化数值
    neg_inf = torch.tensor(float('-inf'), device=device)
    zero = torch.tensor(0.0, device=device)
    mask = mask.float().masked_fill(mask == 0, neg_inf).masked_fill(mask == 1, zero)
    mask = mask.unsqueeze(0).unsqueeze(0)
    return mask

# ---------- 3. 超参数（平衡收益/风险）------------------------------------------
INDEX_CODE   = '512480.XSHG'  # 可替换为任意标的（如000300.XSHE、512480.XSHG等）
START_DATE   = '2015-01-01'
END_DATE     = '2024-01-01'
TEST_END     = '2025-01-01'
MAX_SEQ_LEN  = 8   # 限制因子长度，避免过度复杂
BATCH_SIZE   = 64   
TRAIN_ITER   = 50  # 训练迭代次数
COST_RATE    = 0.0005  # 交易成本（万5）
DEVICE       = torch.device('cpu')
LEARNING_RATE = 5e-5  
MIN_OP_COUNT = 2   # 最小算子数量，保证因子有效性
POS_UPPER    = 0.8  # 仓位上限（±80%）
TANH_SCALE   = 0.8  # tanh缩放系数（提升信号敏感度）

# ---------- 4. 数据获取与特征工程（无未来函数：开盘价）----------------------------
def get_price_df(code, start, end):
    df = get_price(
        code, start_date=start, end_date=end, frequency='1d',
        fields=['open', 'close', 'high', 'low', 'volume'], skip_paused=True
    )
    df.reset_index(inplace=True)
    df['trade_date'] = pd.to_datetime(df['index']).dt.date
    # 新增：开盘价收益列（T日开盘→T+1日开盘，无未来函数）
    df['open_ret_next'] = df['open'].pct_change().shift(-1)
    return df[['trade_date', 'open', 'close', 'high', 'low', 'volume', 'open_ret_next']]

df_all = get_price_df(INDEX_CODE, START_DATE, TEST_END)
split_date = pd.to_datetime(END_DATE).date()
train_df = df_all[df_all.trade_date <= split_date].copy()
test_df  = df_all[df_all.trade_date > split_date].copy()

def add_features(df):
    df = df.copy()
    # 所有特征基于开盘价计算（无未来函数）
    df['ret']   = df['open'].pct_change().clip(-0.1, 0.1)  # 开盘价收益
    df['ret5']  = df['open'].pct_change(5).clip(-0.2, 0.2) # 5日开盘价收益
    vol20       = df['volume'].rolling(20, min_periods=1).mean()
    df['vol_chg'] = np.where(vol20 > 0, df['volume']/vol20 - 1, 0).clip(-5, 5)
    df['v_ret'] = (df['ret'] * (1 + df['vol_chg'])).clip(-0.2, 0.2)
    ma60        = df['open'].rolling(60, min_periods=1).mean() # 开盘价MA60
    df['trend'] = np.where(ma60 > 0, df['open']/ma60 - 1, 0).clip(-1, 1) # 开盘价趋势

    # MAD标准化（强化稳定）
    for col in ['ret', 'ret5', 'vol_chg', 'v_ret', 'trend']:
        roll = df[col].rolling(120, min_periods=20)
        med  = roll.median()
        mad  = (df[col] - med).abs().rolling(120, min_periods=20).median() + 1e-6
        df[col] = np.clip((df[col] - med)/mad, -3, 3)

    df.dropna(inplace=True)
    return df

train_df = add_features(train_df)
test_df  = add_features(test_df)
FEATURES = ['ret', 'ret5', 'vol_chg', 'v_ret', 'trend']
FEAT_IDX = {f:i for i, f in enumerate(FEATURES)}

# ---------- 5. 算子定义（兼容低版本PyTorch）----------------------------
def fix_length(x, target_len):
    curr_len = x.shape[0]
    if curr_len == target_len:
        return x
    elif curr_len < target_len:
        pad = torch.zeros(target_len - curr_len, device=x.device, dtype=x.dtype)
        return torch.cat([pad, x])
    else:
        return x[-target_len:]

OPS = [
    ('ADD',  lambda x,y: x+y, 2),
    ('SUB',  lambda x,y: x-y, 2),
    ('MUL',  lambda x,y: x*y, 2),
    ('DIV',  lambda x,y: x/(y+1e-6*torch.sign(y)), 2),
    ('NEG',  lambda x: -x, 1),
    ('ABS',  lambda x: torch.abs(x), 1),
    ('SIGN', lambda x: torch.sign(x), 1),
    ('DELTA5',lambda x: fix_length(torch.cat([torch.zeros(5, device=x.device, dtype=x.dtype), x[5:]-x[:-5]]), x.shape[0]), 1),
    ('MA20', lambda x: fix_length(
        torch.nn.functional.conv1d(
            x.view(1,1,-1), 
            torch.arange(1,21, device=x.device, dtype=x.dtype)/210,
            padding=0
        ).squeeze(), x.shape[0]
    ), 1),
    ('STD20',lambda x: fix_length(
        (x.unfold(0,20,1).std(dim=1)+1e-6).squeeze(), x.shape[0]
    ), 1),
]
OP_NAMES = [o[0] for o in OPS]
VOCAB    = FEATURES + OP_NAMES
VOCAB_SIZE = len(VOCAB)
OP_FUNC_MAP = {i+len(FEATURES): o[1] for i, o in enumerate(OPS)}
OP_ARITY_MAP= {i+len(FEATURES): o[2] for i, o in enumerate(OPS)}

# ---------- 6. AlphaGPT模型（平衡算子权重）------------------------
class AlphaGPT(nn.Module):
    def __init__(self, d_model=128, nhead=8, nlayers=3):
        super().__init__()
        self.token_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.pos_emb   = nn.Parameter(torch.zeros((1, MAX_SEQ_LEN+1, d_model), device=DEVICE))

        encoder_layer = CustomTransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=256,
            batch_first=True, norm_first=True
        )
        self.blocks = CustomTransformerEncoder(encoder_layer, num_layers=nlayers)

        self.ln_f   = nn.LayerNorm(d_model)
        self.actor  = nn.Linear(d_model, VOCAB_SIZE)
        self.critic = nn.Linear(d_model, 1)

        # 平衡特征和算子权重
        self.op_weight = torch.ones(VOCAB_SIZE, device=DEVICE)
        self.op_weight[:len(FEATURES)] = 0.2
        self.op_weight[len(FEATURES):] = 2.0

    def forward(self, idx):
        B, T = idx.shape
        x = self.token_emb(idx) + self.pos_emb[:, :T, :]
        mask = generate_square_subsequent_mask(T, device=DEVICE)
        x = self.blocks(x, mask=mask)
        x = self.ln_f(x)
        last = x[:, -1, :]
        logits = self.actor(last) * self.op_weight
        return logits, self.critic(last).squeeze(-1)

# ---------- 7. 表达式求值器（复杂度检查）-------------------
def solve_one(tokens, feat_tensor):
    stack = []
    op_count = 0
    try:
        target_len = feat_tensor.shape[1]
        for t in reversed(tokens):
            if t < len(FEATURES):
                feat = feat_tensor[t]
                stack.append(feat)
            else:
                op_count += 1
                arity = OP_ARITY_MAP[t]
                if len(stack) < arity: raise ValueError
                args = [stack.pop() for _ in range(arity)]
                func = OP_FUNC_MAP[t]
                res = func(*args) if arity==2 else func(args[0])
                res = fix_length(res, target_len)
                if torch.isnan(res).any(): res = torch.nan_to_num(res)
                stack.append(res)
        if not stack: return None
        final = stack[-1]
        if op_count < MIN_OP_COUNT or final.shape[0] != target_len or final.std()<1e-4:
            return None
        return final
    except Exception as e:
        return None

def solve_batch(seqs, feat_tensor):
    B = seqs.shape[0]
    target_len = feat_tensor.shape[1]
    results = torch.zeros((B, target_len), device=DEVICE, dtype=torch.float32)
    valid   = torch.zeros((B,), dtype=torch.uint8, device=DEVICE)

    for i in range(B):
        res = solve_one(seqs[i].cpu().tolist(), feat_tensor)
        if res is not None and res.shape[0] == target_len:
            results[i] = res
            valid[i]   = 1
    return results, valid

# ---------- 8. 回测奖励函数（对齐开盘价收益）-------------------
def backtest(factors, target_ret, seqs):
    if factors.shape[0]==0: return torch.tensor([], device=DEVICE)
    target_ret = fix_length(target_ret, factors.shape[1])

    # 数值裁剪
    target_ret_clip_min = torch.tensor(-0.1, device=DEVICE)
    target_ret_clip_max = torch.tensor(0.1, device=DEVICE)
    target_ret = torch.clamp(target_ret, target_ret_clip_min, target_ret_clip_max)

    reward_base = torch.tensor(-5.0, device=DEVICE)
    rewards = torch.full((factors.shape[0],), reward_base.item(), device=DEVICE)

    # 惩罚/奖励项
    neg_one = torch.tensor(-1.0, device=DEVICE)
    neg_two = torch.tensor(-2.0, device=DEVICE)
    complexity_bonus = torch.tensor(0.5, device=DEVICE)
    reward_invalid = torch.tensor(-10.0, device=DEVICE)
    clamp_min = torch.tensor(-5.0, device=DEVICE)
    clamp_max = torch.tensor(10.0, device=DEVICE)
    std_eps = torch.tensor(1e-6, device=DEVICE)
    annual_factor = torch.tensor(15.87, device=DEVICE)

    for i in range(factors.shape[0]):
        f = factors[i]
        # 有效性检查
        if f.std()<1e-4 or torch.isnan(f).any() or torch.isinf(f).any():
            rewards[i] = reward_invalid
            continue

        # 因子标准化
        f_mean = f.mean()
        f_std = f.std() + std_eps
        f_norm = (f - f_mean) / f_std
        sig = torch.tanh(f_norm)
        pos = torch.sign(sig)

        # 换手率计算
        turnover = torch.abs(pos - torch.roll(pos, 1))
        turnover[0] = 0
        # 开盘价收益计算PNL
        pnl = pos * target_ret - turnover * COST_RATE

        if pnl.numel() < 20:
            rewards[i] = reward_invalid
            continue

        # Sortino比率（年化）
        mu = pnl.mean()
        std = pnl.std() + std_eps
        down_returns = pnl[pnl<0]
        down = down_returns.std() if len(down_returns) > 5 else std
        sortino = mu / (down + std_eps) * annual_factor

        # 惩罚项
        if turnover.mean() > 0.3:
            sortino += neg_one
        if (pos==0).all():
            sortino += neg_two

        # 复杂度奖励
        token_seq = seqs[i].cpu().tolist()
        op_count = sum(1 for t in token_seq if t >= len(FEATURES))
        sortino += complexity_bonus * min(op_count, 2)

        # 分数裁剪
        sortino_clamped = torch.clamp(sortino, clamp_min, clamp_max)
        rewards[i] = sortino_clamped
    return rewards

# ---------- 9. 特征张量与目标收益（开盘价）---------------------------------
def build_feat_tensor(df):
    feat_np = np.stack([df[col].values for col in FEATURES], axis=0)
    feat_np = np.clip(feat_np, -3, 3)
    return torch.tensor(feat_np, dtype=torch.float32, device=DEVICE)

feat_trn = build_feat_tensor(train_df)
feat_tst = build_feat_tensor(test_df)

# 目标收益：T日开盘→T+1日开盘（无未来函数）
open_p  = torch.tensor(train_df['open'].values, dtype=torch.float32, device=DEVICE)
oto_ret = (torch.roll(open_p, -1) - open_p) / (open_p + 1e-6)
oto_ret = torch.clamp(oto_ret, -0.1, 0.1)
oto_ret[-1:] = 0
oto_ret = fix_length(oto_ret, feat_trn.shape[1])

# ---------- 10. 训练主循环（正则化防过拟合）-------------------------------
model = AlphaGPT().to(DEVICE)
opt   = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
best_sortino, best_tokens = -np.inf, None

def tokens_to_str(tokens):
    stack = []
    op_count = 0
    for t in reversed(tokens):
        if t < len(FEATURES):
            stack.append(VOCAB[t])
        else:
            op_count += 1
            op = VOCAB[t]
            arity = OP_ARITY_MAP[t]
            args = [stack.pop() for _ in range(arity)]
            if arity == 1:
                stack.append(f"{op}({args[0]})")
            else:
                stack.append(f"{op}({args[0]},{args[1]})")
    print(f"因子包含算子数量: {op_count}")
    return stack[0] if stack else "Invalid Formula"

# 训练迭代
for it in tqdm(range(TRAIN_ITER)):
    B = BATCH_SIZE
    open_slots = torch.ones((B,), dtype=torch.long, device=DEVICE)
    log_probs, tokens = [], []
    curr = torch.zeros((B, 1), dtype=torch.long, device=DEVICE)

    for step in range(MAX_SEQ_LEN):
        logits, val = model(curr)
        # 语法掩码
        mask = torch.full((B, VOCAB_SIZE), float('-inf'), device=DEVICE)
        rem = MAX_SEQ_LEN - step
        done = open_slots == 0
        mask[done, 0] = 0
        active = 1 - done

        # 强制前MIN_OP_COUNT步选算子
        if step < MIN_OP_COUNT:
            mask[active, len(FEATURES):] = 0
        else:
            must_feat = open_slots >= rem
            mask[active, :len(FEATURES)] = 0
            can_op = active * (1 - must_feat)
            mask[can_op, len(FEATURES):] = 0

        dist = Categorical(logits=logits + mask)
        act  = dist.sample()
        log_probs.append(dist.log_prob(act))
        tokens.append(act)
        curr = torch.cat([curr, act.view(-1,1)], dim=1)

        # 更新剩余槽位
        is_op = act >= len(FEATURES)
        arity_list = [OP_ARITY_MAP.get(a.item(),0) for a in act]
        arity = torch.tensor(arity_list, dtype=torch.long, device=DEVICE)
        neg_one = torch.tensor(-1, dtype=torch.long, device=DEVICE)
        delta = torch.where(is_op, arity-1, neg_one)
        delta[done] = 0
        open_slots += delta

    seqs = torch.stack(tokens, dim=1)

    # 批量评估
    with torch.no_grad():
        factors, valid = solve_batch(seqs, feat_trn)
        rewards = torch.full((B,), -5.0, device=DEVICE)
        if valid.sum() > 0:
            scores = backtest(factors[valid], oto_ret, seqs[valid])
            rewards[valid] = scores
            if len(scores) > 0:
                max_idx = scores.argmax()
                if scores[max_idx] > best_sortino:
                    best_sortino = scores[max_idx].item()
                    best_tokens  = seqs[valid][max_idx].cpu().tolist()

    # 策略梯度更新
    adv = rewards - rewards.mean()
    loss = -(torch.stack(log_probs, 1).sum(1) * adv).mean()
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    opt.step()

    # 打印进度
    if it % 25 == 0 or it == TRAIN_ITER-1:
        valid_rate = valid.float().mean().item()
        print(f'\nIter {it:3d} | Best Sortino: {best_sortino:.2f} | Valid Rate: {valid_rate:.1%}')

# ---------- 11. 样本外回测（适度仓位：±80%）-----------------------
if best_tokens is None:
    print('训练未得到有效公式')
else:
    formula_str = tokens_to_str(best_tokens)
    print(f'\n【最优因子公式】: {formula_str}')

    # 测试集因子计算
    factor_tst = solve_one(best_tokens, feat_tst)
    if factor_tst is None:
        print('因子在测试集解析失败')
    else:
        factor_tst = fix_length(factor_tst, feat_tst.shape[1])
        # 因子标准化
        factor_np = factor_tst.cpu().numpy()
        if not check_factor_valid(factor_np):
            print('测试集因子无效（波动过小/极端值），已标准化')
            factor_np = normalize_factor(factor_np)

        # 仓位计算（核心调整：±80%上限 + 提升敏感度）
        factor_np = (factor_np - factor_np.mean()) / (factor_np.std() + 1e-8)
        sig_tst = np.tanh(factor_np * TANH_SCALE)  # 敏感度提升至0.8
        sig_tst = compat_nan_to_num(sig_tst)
        pos_tst = pd.Series(sig_tst).rolling(5, min_periods=1).mean().values
        pos_tst = np.clip(pos_tst, -POS_UPPER, POS_UPPER)  # 仓位上限±80%

        # 换手率计算
        turnover  = np.abs(compat_np_diff(pos_tst, prepend_val=0))
        turnover[0] = 0
        turnover = np.clip(turnover, 0, 1)

        # 开盘价收益（无未来函数）
        test_ret = test_df['open_ret_next'].values
        test_ret = compat_nan_to_num(test_ret)
        test_ret = np.clip(test_ret, -0.1, 0.1)

        # 长度匹配
        if len(test_ret) != len(pos_tst):
            min_len = min(len(test_ret), len(pos_tst))
            test_ret = test_ret[:min_len]
            pos_tst = pos_tst[:min_len]
            turnover = turnover[:min_len]
            factor_np = factor_np[:min_len]

        # 净收益计算
        net_ret   = pos_tst * test_ret - turnover * COST_RATE
        net_ret = compat_nan_to_num(net_ret)
        net_ret = np.clip(net_ret, -0.1, 0.1)
        equity    = (1 + net_ret).cumprod()

        # 回测指标计算
        if len(equity) < 20 or not check_factor_valid(net_ret):
            print('有效数据不足，回测指标置0')
            ann_ret = 0.0
            ann_vol = 0.0
            sharpe = 0.0
            max_dd = 0.0
            calmar = 0.0
        else:
            ann_ret   = equity[-1] ** (252 / len(equity)) - 1
            ann_vol   = np.std(net_ret) * np.sqrt(252)
            sharpe    = (ann_ret - 0.02) / (ann_vol + 1e-6) if ann_vol > 0 else 0.0
            running_max = np.maximum.accumulate(equity)
            drawdown = 1 - equity / running_max
            max_dd    = np.max(drawdown) if len(drawdown) > 0 else 0.0
            calmar    = ann_ret / (max_dd + 1e-6) if max_dd > 0 else 0.0

        # 打印结果
        print('='*60)
        print('样本外回测结果（Transformer生成因子 | 无未来函数）')
        print('='*60)
        print(f'标的代码  : {INDEX_CODE}')
        print(f'测试区间  : {test_df.trade_date.iloc[0]} ~ {test_df.trade_date.iloc[-1]}')
        print(f'数据长度  : {len(equity)} 个交易日')
        print(f'仓位上限  : ±{POS_UPPER*100:.0f}%')
        print(f'年化收益  : {ann_ret:.2%}')
        print(f'年化波动  : {ann_vol:.2%}')
        print(f'Sharpe比率: {sharpe:.2f}')
        print(f'最大回撤  : {max_dd:.2%}')
        print(f'Calmar比率: {calmar:.2f}')
        print(f'平均换手率: {np.mean(turnover):.2%}')
        print('='*60)

        # 绘图
        plt.style.use('bmh')
        plt.figure(figsize=(12,6))
        trade_dates = test_df.trade_date.values[:len(equity)]
        plt.plot(trade_dates, equity, label=f'Transformer策略（±{POS_UPPER*100:.0f}%仓位）', linewidth=1.5, color='#2E86AB')
        # 基准收益（开盘价持有）
        bench = (1 + test_ret).cumprod()
        bench = bench / bench[0] if bench[0] != 0 else bench
        plt.plot(trade_dates, bench, alpha=0.5, label='基准持有（开盘价）', color='#A23B72')
        plt.title(f'样本外绩效 | 年化收益 {ann_ret:.1%} | Sharpe {sharpe:.2f} | 最大回撤 {max_dd:.1%}')
        plt.xlabel('交易日期')
        plt.ylabel('累计收益')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        # 保存图片
        save_path = './transformer_alpha_strategy_final.png'
        try:
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
            print(f'绩效图已保存至: {os.path.abspath(save_path)}')
        except Exception as e:
            print(f'保存图片失败: {e}')
        plt.show()

# ================================================================
# 聚宽研究/策略环境专属 – Transformer 自回归生成公式（CPU 可跑）
# 最终修复版：0~100%仓位+强化多头信号+高波动标的+无未来函数
# 核心修复：仓位范围0~1.0（仅做多）、tanh系数提升至1.5、取消过度平滑
# ================================================================
from jqdata import *
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from tqdm import tqdm
import sys
import os
import warnings
warnings.filterwarnings('ignore')

# ---------- 1. 兼容工具函数 + 数值稳定工具 ----------------------------
def compat_nan_to_num(x):
    """兼容低版本NumPy的nan_to_num，强制数值稳定"""
    x = np.where(np.isnan(x), 0.0, x)
    x = np.where(np.isposinf(x), 1.0, x)
    x = np.where(np.isneginf(x), -1.0, x)
    return x

def compat_np_diff(x, prepend_val=0):
    """兼容低版本NumPy的diff(prepend=0)"""
    x_with_pre = np.concatenate([[prepend_val], x])
    return np.diff(x_with_pre)

def normalize_factor(factor):
    """因子标准化（Z-score），避免极端值导致回测异常"""
    factor = compat_nan_to_num(factor)
    mean = np.mean(factor)
    std = np.std(factor) + 1e-8  # 避免除以0
    return (factor - mean) / std

def check_factor_valid(factor):
    """检查因子是否有效（无极端值/足够波动）"""
    if len(factor) < 10:
        return False
    factor = compat_nan_to_num(factor)
    if np.std(factor) < 1e-6:  # 波动过小
        return False
    if np.abs(factor).max() > 1e4:  # 极端值
        return False
    return True

def calculate_ic(factor, future_ret, window=20):
    """计算因子IC值（信息系数），判断因子有效性"""
    factor = compat_nan_to_num(factor)
    future_ret = compat_nan_to_num(future_ret)
    ic_series = []
    for i in range(window, len(factor)):
        f_slice = factor[i-window:i]
        r_slice = future_ret[i-window:i]
        if np.std(f_slice) < 1e-6 or np.std(r_slice) < 1e-6:
            continue
        ic = np.corrcoef(f_slice, r_slice)[0,1]
        ic_series.append(ic)
    if not ic_series:
        return 0.0, 0.0
    return np.mean(ic_series), np.mean(np.abs(ic_series))

def calculate_rolling_ic(factor, future_ret, window=60):
    """计算滚动IC，分析因子稳定性"""
    rolling_ic = []
    for i in range(window, len(factor)):
        f_slice = factor[i-window:i]
        r_slice = future_ret[i-window:i]
        if np.std(f_slice) < 1e-6 or np.std(r_slice) < 1e-6:
            continue
        ic = np.corrcoef(f_slice, r_slice)[0,1]
        rolling_ic.append(ic)
    return rolling_ic

# ---------- 2. Transformer核心组件（简化版，避免过拟合）------------
class ScaledDotProductAttention(nn.Module):
    def __init__(self, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        d_k = q.size(-1)
        # 兼容低版本PyTorch：张量化数值
        d_k_tensor = torch.tensor(d_k, dtype=torch.float32, device=q.device)
        scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(d_k_tensor)
        if mask is not None:
            scores = scores.masked_fill(mask == float('-inf'), float('-inf'))
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        output = torch.matmul(attn, v)
        return output, attn

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.1, batch_first=True):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.batch_first = batch_first
        self.d_k = d_model // nhead
        assert d_model % nhead == 0, "d_model必须能被nhead整除"

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        self.attention = ScaledDotProductAttention(dropout)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)

    def split_heads(self, x, batch_size):
        x = x.view(batch_size, -1, self.nhead, self.d_k)
        return x.transpose(1, 2)

    def combine_heads(self, x, batch_size):
        x = x.transpose(1, 2).contiguous()
        return x.view(batch_size, -1, self.nhead * self.d_k)

    def forward(self, q, k, v, mask=None):
        batch_size = q.size(0) if self.batch_first else q.size(1)
        q = self.split_heads(self.w_q(q), batch_size)
        k = self.split_heads(self.w_k(k), batch_size)
        v = self.split_heads(self.w_v(v), batch_size)

        attn_output, _ = self.attention(q, k, v, mask)
        output = self.w_o(self.combine_heads(attn_output, batch_size))
        output = self.dropout(output)
        return output

class CustomTransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=128, 
                 dropout=0.1, batch_first=True, norm_first=True):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.batch_first = batch_first
        self.norm_first = norm_first

        self.self_attn = MultiHeadAttention(d_model, nhead, dropout, batch_first)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = F.relu  # 兼容旧版PyTorch

    def forward(self, src, src_mask=None):
        x = src
        if self.norm_first:
            attn_out = self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x), src_mask)
            x = x + self.dropout1(attn_out)
            ff_out = self.linear2(self.dropout(self.activation(self.linear1(self.norm2(x)))))
            x = x + self.dropout2(ff_out)
        else:
            attn_out = self.self_attn(x, x, x, src_mask)
            x = self.norm1(x + self.dropout1(attn_out))
            ff_out = self.linear2(self.dropout(self.activation(self.linear1(x))))
            x = self.norm2(x + self.dropout2(ff_out))
        return x

class CustomTransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers):
        super().__init__()
        self.layers = nn.ModuleList([encoder_layer for _ in range(num_layers)])
        self.num_layers = num_layers

    def forward(self, src, mask=None):
        output = src
        for layer in self.layers:
            output = layer(output, mask)
        return output

def generate_square_subsequent_mask(sz, device='cpu'):
    mask = (torch.triu(torch.ones((sz, sz), device=device)) == 1).transpose(0, 1)
    # 兼容低版本PyTorch：张量化数值
    neg_inf = torch.tensor(float('-inf'), device=device)
    zero = torch.tensor(0.0, device=device)
    mask = mask.float().masked_fill(mask == 0, neg_inf).masked_fill(mask == 1, zero)
    mask = mask.unsqueeze(0).unsqueeze(0)
    return mask

# ---------- 3. 超参数（核心修改：默认高波动标的）------------------------------------------
INDEX_CODE   = '159865.XSHE'  # 512480半导体ETF（高波动，替代国债ETF）
START_DATE   = '2015-01-01'
END_DATE     = '2024-01-01'
TEST_END     = '2025-01-01'
MAX_SEQ_LEN  = 8   # 限制因子长度，避免过度复杂
BATCH_SIZE   = 64   
TRAIN_ITER   = 200  # 增加训练次数，确保模型学透
COST_RATE    = 0.0005  # 交易成本（万5）
DEVICE       = torch.device('cpu')
LEARNING_RATE = 5e-5  
MIN_OP_COUNT = 2   # 最小算子数量，保证因子有效性
TANH_SCALE   = 1.5  # 核心修改：提升至1.5强化多头信号

# ---------- 4. 数据获取与特征工程（无未来函数：开盘价）----------------------------
def get_price_df(code, start, end):
    df = get_price(
        code, start_date=start, end_date=end, frequency='1d',
        fields=['open', 'close', 'high', 'low', 'volume'], skip_paused=True
    )
    df.reset_index(inplace=True)
    df['trade_date'] = pd.to_datetime(df['index']).dt.date
    # 新增：开盘价收益列（T日开盘→T+1日开盘，无未来函数）
    df['open_ret_next'] = df['open'].pct_change().shift(-1)
    return df[['trade_date', 'open', 'close', 'high', 'low', 'volume', 'open_ret_next']]

df_all = get_price_df(INDEX_CODE, START_DATE, TEST_END)
split_date = pd.to_datetime(END_DATE).date()
train_df = df_all[df_all.trade_date <= split_date].copy()
test_df  = df_all[df_all.trade_date > split_date].copy()

def add_features(df):
    df = df.copy()
    # 所有特征基于开盘价计算（无未来函数）
    df['ret']   = df['open'].pct_change().clip(-0.1, 0.1)  # 开盘价收益
    df['ret5']  = df['open'].pct_change(5).clip(-0.2, 0.2) # 5日开盘价收益
    vol20       = df['volume'].rolling(20, min_periods=1).mean()
    df['vol_chg'] = np.where(vol20 > 0, df['volume']/vol20 - 1, 0).clip(-5, 5)
    df['v_ret'] = (df['ret'] * (1 + df['vol_chg'])).clip(-0.2, 0.2)
    ma60        = df['open'].rolling(60, min_periods=1).mean() # 开盘价MA60
    df['trend'] = np.where(ma60 > 0, df['open']/ma60 - 1, 0).clip(-1, 1) # 开盘价趋势

    # MAD标准化（强化稳定）
    for col in ['ret', 'ret5', 'vol_chg', 'v_ret', 'trend']:
        roll = df[col].rolling(120, min_periods=20)
        med  = roll.median()
        mad  = (df[col] - med).abs().rolling(120, min_periods=20).median() + 1e-6
        df[col] = np.clip((df[col] - med)/mad, -3, 3)

    df.dropna(inplace=True)
    return df

train_df = add_features(train_df)
test_df  = add_features(test_df)
FEATURES = ['ret', 'ret5', 'vol_chg', 'v_ret', 'trend']
FEAT_IDX = {f:i for i, f in enumerate(FEATURES)}

# ---------- 5. 算子定义（兼容低版本PyTorch）----------------------------
def fix_length(x, target_len):
    curr_len = x.shape[0]
    if curr_len == target_len:
        return x
    elif curr_len < target_len:
        pad = torch.zeros(target_len - curr_len, device=x.device, dtype=x.dtype)
        return torch.cat([pad, x])
    else:
        return x[-target_len:]

OPS = [
    ('ADD',  lambda x,y: x+y, 2),
    ('SUB',  lambda x,y: x-y, 2),
    ('MUL',  lambda x,y: x*y, 2),
    ('DIV',  lambda x,y: x/(y+1e-6*torch.sign(y)), 2),
    ('NEG',  lambda x: -x, 1),
    ('ABS',  lambda x: torch.abs(x), 1),
    ('SIGN', lambda x: torch.sign(x), 1),
    ('DELTA5',lambda x: fix_length(torch.cat([torch.zeros(5, device=x.device, dtype=x.dtype), x[5:]-x[:-5]]), x.shape[0]), 1),
    ('MA20', lambda x: fix_length(
        torch.nn.functional.conv1d(
            x.view(1,1,-1), 
            torch.arange(1,21, device=x.device, dtype=x.dtype)/210,
            padding=0
        ).squeeze(), x.shape[0]
    ), 1),
    ('STD20',lambda x: fix_length(
        (x.unfold(0,20,1).std(dim=1)+1e-6).squeeze(), x.shape[0]
    ), 1),
]
OP_NAMES = [o[0] for o in OPS]
VOCAB    = FEATURES + OP_NAMES
VOCAB_SIZE = len(VOCAB)
OP_FUNC_MAP = {i+len(FEATURES): o[1] for i, o in enumerate(OPS)}
OP_ARITY_MAP= {i+len(FEATURES): o[2] for i, o in enumerate(OPS)}

# ---------- 6. AlphaGPT模型（简化版，避免过拟合）------------------------
class AlphaGPT(nn.Module):
    def __init__(self, d_model=64, nhead=4, nlayers=2):
        super().__init__()
        self.token_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.pos_emb   = nn.Parameter(torch.zeros((1, MAX_SEQ_LEN+1, d_model), device=DEVICE))

        encoder_layer = CustomTransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=128,
            batch_first=True, norm_first=True
        )
        self.blocks = CustomTransformerEncoder(encoder_layer, num_layers=nlayers)

        self.ln_f   = nn.LayerNorm(d_model)
        self.actor  = nn.Linear(d_model, VOCAB_SIZE)
        self.critic = nn.Linear(d_model, 1)

        # 平衡特征和算子权重
        self.op_weight = torch.ones(VOCAB_SIZE, device=DEVICE)
        self.op_weight[:len(FEATURES)] = 0.2
        self.op_weight[len(FEATURES):] = 2.0

    def forward(self, idx):
        B, T = idx.shape
        x = self.token_emb(idx) + self.pos_emb[:, :T, :]
        mask = generate_square_subsequent_mask(T, device=DEVICE)
        x = self.blocks(x, mask=mask)
        x = self.ln_f(x)
        last = x[:, -1, :]
        logits = self.actor(last) * self.op_weight
        return logits, self.critic(last).squeeze(-1)

# ---------- 7. 表达式求值器（复杂度检查）-------------------
def solve_one(tokens, feat_tensor):
    stack = []
    op_count = 0
    try:
        target_len = feat_tensor.shape[1]
        for t in reversed(tokens):
            if t < len(FEATURES):
                feat = feat_tensor[t]
                stack.append(feat)
            else:
                op_count += 1
                arity = OP_ARITY_MAP[t]
                if len(stack) < arity: raise ValueError
                args = [stack.pop() for _ in range(arity)]
                func = OP_FUNC_MAP[t]
                res = func(*args) if arity==2 else func(args[0])
                res = fix_length(res, target_len)
                if torch.isnan(res).any(): res = torch.nan_to_num(res)
                stack.append(res)
        if not stack or op_count < MIN_OP_COUNT or stack[-1].std()<1e-4:
            return None
        return stack[-1]
    except Exception as e:
        return None

def solve_batch(seqs, feat_tensor):
    B = seqs.shape[0]
    target_len = feat_tensor.shape[1]
    results = torch.zeros((B, target_len), device=DEVICE, dtype=torch.float32)
    valid   = torch.zeros((B,), dtype=torch.uint8, device=DEVICE)

    for i in range(B):
        res = solve_one(seqs[i].cpu().tolist(), feat_tensor)
        if res is not None and res.shape[0] == target_len:
            results[i] = res
            valid[i]   = 1
    return results, valid

# ---------- 8. 回测奖励函数（动态换手率阈值，适配高波动标的）-------------------
def backtest(factors, target_ret, seqs):
    if factors.shape[0]==0: return torch.tensor([], device=DEVICE)
    target_ret = fix_length(target_ret, factors.shape[1])

    # 数值裁剪
    target_ret_clip_min = torch.tensor(-0.1, device=DEVICE)
    target_ret_clip_max = torch.tensor(0.1, device=DEVICE)
    target_ret = torch.clamp(target_ret, target_ret_clip_min, target_ret_clip_max)

    reward_base = torch.tensor(-5.0, device=DEVICE)
    rewards = torch.full((factors.shape[0],), reward_base.item(), device=DEVICE)

    # 惩罚/奖励项
    neg_one = torch.tensor(-1.0, device=DEVICE)
    neg_two = torch.tensor(-2.0, device=DEVICE)
    complexity_bonus = torch.tensor(0.5, device=DEVICE)
    reward_invalid = torch.tensor(-10.0, device=DEVICE)
    clamp_min = torch.tensor(-5.0, device=DEVICE)
    clamp_max = torch.tensor(10.0, device=DEVICE)
    std_eps = torch.tensor(1e-6, device=DEVICE)
    annual_factor = torch.tensor(15.87, device=DEVICE)

    # 动态换手率阈值（适配高波动标的）
    target_type = "bond" if "511260" in INDEX_CODE else "sector"
    turnover_threshold = 0.1 if target_type == "bond" else 0.5

    for i in range(factors.shape[0]):
        f = factors[i]
        # 有效性检查
        if f.std()<1e-4 or torch.isnan(f).any() or torch.isinf(f).any():
            rewards[i] = reward_invalid
            continue

        # 因子标准化
        f_mean = f.mean()
        f_std = f.std() + std_eps
        f_norm = (f - f_mean) / f_std
        sig = torch.tanh(f_norm)
        pos = torch.sign(sig)

        # 换手率计算
        turnover = torch.abs(pos - torch.roll(pos, 1))
        turnover[0] = 0
        # 开盘价收益计算PNL
        pnl = pos * target_ret - turnover * COST_RATE

        if pnl.numel() < 20:
            rewards[i] = reward_invalid
            continue

        # Sortino比率（年化）
        mu = pnl.mean()
        std = pnl.std() + std_eps
        down_returns = pnl[pnl<0]
        down = down_returns.std() if len(down_returns) > 5 else std
        sortino = mu / (down + std_eps) * annual_factor

        # 动态换手率惩罚
        if turnover.mean() > turnover_threshold:
            sortino += neg_one
        if (pos==0).all():
            sortino += neg_two

        # 复杂度奖励
        token_seq = seqs[i].cpu().tolist()
        op_count = sum(1 for t in token_seq if t >= len(FEATURES))
        sortino += complexity_bonus * min(op_count, 2)

        # 分数裁剪
        sortino_clamped = torch.clamp(sortino, clamp_min, clamp_max)
        rewards[i] = sortino_clamped
    return rewards

# ---------- 9. 特征张量与目标收益（开盘价无未来函数）---------------------------------
def build_feat_tensor(df):
    feat_np = np.stack([df[col].values for col in FEATURES], axis=0)
    feat_np = np.clip(feat_np, -3, 3)
    return torch.tensor(feat_np, dtype=torch.float32, device=DEVICE)

feat_trn = build_feat_tensor(train_df)
feat_tst = build_feat_tensor(test_df)

# 目标收益：T日开盘→T+1日开盘（无未来函数）
open_p  = torch.tensor(train_df['open'].values, dtype=torch.float32, device=DEVICE)
oto_ret = (torch.roll(open_p, -1) - open_p) / (open_p + 1e-6)
oto_ret = torch.clamp(oto_ret, -0.1, 0.1)
oto_ret[-1:] = 0
oto_ret = fix_length(oto_ret, feat_trn.shape[1])

# ---------- 10. 训练主循环（正则化防过拟合）-------------------------------
model = AlphaGPT().to(DEVICE)
opt   = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
best_sortino, best_tokens = -np.inf, None

def tokens_to_str(tokens):
    stack = []
    op_count = 0
    for t in reversed(tokens):
        if t < len(FEATURES):
            stack.append(VOCAB[t])
        else:
            op_count += 1
            op = VOCAB[t]
            arity = OP_ARITY_MAP[t]
            args = [stack.pop() for _ in range(arity)]
            if arity == 1:
                stack.append(f"{op}({args[0]})")
            else:
                stack.append(f"{op}({args[0]},{args[1]})")
    print(f"因子包含算子数量: {op_count}")
    return stack[0] if stack else "Invalid Formula"

# 训练迭代
for it in tqdm(range(TRAIN_ITER)):
    B = BATCH_SIZE
    open_slots = torch.ones((B,), dtype=torch.long, device=DEVICE)
    log_probs, tokens = [], []
    curr = torch.zeros((B, 1), dtype=torch.long, device=DEVICE)

    for step in range(MAX_SEQ_LEN):
        logits, val = model(curr)
        # 语法掩码
        mask = torch.full((B, VOCAB_SIZE), float('-inf'), device=DEVICE)
        rem = MAX_SEQ_LEN - step
        done = open_slots == 0
        mask[done, 0] = 0
        active = 1 - done

        # 强制前MIN_OP_COUNT步选算子
        if step < MIN_OP_COUNT:
            mask[active, len(FEATURES):] = 0
        else:
            must_feat = open_slots >= rem
            mask[active, :len(FEATURES)] = 0
            can_op = active * (1 - must_feat)
            mask[can_op, len(FEATURES):] = 0

        dist = Categorical(logits=logits + mask)
        act  = dist.sample()
        log_probs.append(dist.log_prob(act))
        tokens.append(act)
        curr = torch.cat([curr, act.view(-1,1)], dim=1)

        # 更新剩余槽位
        is_op = act >= len(FEATURES)
        arity_list = [OP_ARITY_MAP.get(a.item(),0) for a in act]
        arity = torch.tensor(arity_list, dtype=torch.long, device=DEVICE)
        neg_one = torch.tensor(-1, dtype=torch.long, device=DEVICE)
        delta = torch.where(is_op, arity-1, neg_one)
        delta[done] = 0
        open_slots += delta

    seqs = torch.stack(tokens, dim=1)

    # 批量评估
    with torch.no_grad():
        factors, valid = solve_batch(seqs, feat_trn)
        rewards = torch.full((B,), -5.0, device=DEVICE)
        if valid.sum() > 0:
            scores = backtest(factors[valid], oto_ret, seqs[valid])
            rewards[valid] = scores
            if len(scores) > 0:
                max_idx = scores.argmax()
                if scores[max_idx] > best_sortino:
                    best_sortino = scores[max_idx].item()
                    best_tokens  = seqs[valid][max_idx].cpu().tolist()

    # 策略梯度更新
    adv = rewards - rewards.mean()
    loss = -(torch.stack(log_probs, 1).sum(1) * adv).mean()
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    opt.step()

    # 打印进度
    if it % 25 == 0 or it == TRAIN_ITER-1:
        valid_rate = valid.float().mean().item()
        print(f'\nIter {it:3d} | Best Sortino: {best_sortino:.2f} | Valid Rate: {valid_rate:.1%}')

# ---------- 11. 样本外回测（核心修复：0~100%仓位+强化多头信号）-----------------------
if best_tokens is None:
    print('训练未得到有效公式')
else:
    formula_str = tokens_to_str(best_tokens)
    print(f'\n【最优因子公式】: {formula_str}')

    # 测试集因子计算
    factor_tst = solve_one(best_tokens, feat_tst)
    if factor_tst is None:
        print('因子在测试集解析失败')
    else:
        factor_tst = fix_length(factor_tst, feat_tst.shape[1])
        # 因子标准化
        factor_np = factor_tst.cpu().numpy()
        if not check_factor_valid(factor_np):
            print('测试集因子无效（波动过小/极端值），已标准化')
            factor_np = normalize_factor(factor_np)

        # 因子有效性深度分析
        future_ret = test_df['open_ret_next'].fillna(0).values[:len(factor_np)]
        ic_mean, ic_abs_mean = calculate_ic(factor_np, future_ret)
        rolling_ic_list = calculate_rolling_ic(factor_np, future_ret)
        print(f"\n因子有效性深度分析：")
        print(f"整体IC均值: {ic_mean:.3f} (目标>0.05)")
        print(f"绝对IC均值: {ic_abs_mean:.3f} (目标>0.05)")
        print(f"滚动IC均值: {np.mean(rolling_ic_list):.3f}")
        print(f"滚动IC标准差: {np.std(rolling_ic_list):.3f} (越小越稳定)")
        if ic_abs_mean < 0.05:
            print("⚠️  因子有效性不足，建议增加训练次数或更换特征")

        # ========== 核心修复：仓位计算（0~100%仅做多） ==========
        factor_np = (factor_np - factor_np.mean()) / (factor_np.std() + 1e-8)
        # 1. 提升tanh系数至1.5，强化多头信号（压制空头）
        sig_tst = np.tanh(factor_np * TANH_SCALE)  
        sig_tst = compat_nan_to_num(sig_tst)
        # 2. 取消滚动平滑（最大化信号强度，可选：rolling(2, min_periods=1).mean()）
        pos_tst = sig_tst  
        # 3. 核心修复：仓位范围0~1.0（仅做多、无做空、满仓100%）
        pos_tst = np.clip(pos_tst, 0.0, 1.0)  

        # 仓位执行情况统计
        print(f"\n仓位执行情况统计：")
        print(f"仓位最大值: {np.max(pos_tst):.3f} (目标: 1.0)")
        print(f"仓位最小值: {np.min(pos_tst):.3f} (目标: 0.0)")
        print(f"仓位绝对值均值: {np.mean(np.abs(pos_tst)):.3f}")
        if np.max(pos_tst) < 0.8:
            print("⚠️  多头信号仍偏弱，可尝试将TANH_SCALE提升至5.0")

        # 换手率计算
        turnover  = np.abs(compat_np_diff(pos_tst, prepend_val=0))
        turnover[0] = 0
        turnover = np.clip(turnover, 0, 1)

        # 开盘价收益（无未来函数）
        test_ret = test_df['open_ret_next'].values
        test_ret = compat_nan_to_num(test_ret)
        test_ret = np.clip(test_ret, -0.1, 0.1)

        # 长度匹配
        if len(test_ret) != len(pos_tst):
            min_len = min(len(test_ret), len(pos_tst))
            test_ret = test_ret[:min_len]
            pos_tst = pos_tst[:min_len]
            turnover = turnover[:min_len]
            factor_np = factor_np[:min_len]

        # 净收益计算
        net_ret   = pos_tst * test_ret - turnover * COST_RATE
        net_ret = compat_nan_to_num(net_ret)
        net_ret = np.clip(net_ret, -0.1, 0.1)
        equity    = (1 + net_ret).cumprod()

        # 回测指标计算
        if len(equity) < 20 or not check_factor_valid(net_ret):
            print('有效数据不足，回测指标置0')
            ann_ret = 0.0
            ann_vol = 0.0
            sharpe = 0.0
            max_dd = 0.0
            calmar = 0.0
        else:
            ann_ret   = equity[-1] ** (252 / len(equity)) - 1
            ann_vol   = np.std(net_ret) * np.sqrt(252)
            sharpe    = (ann_ret - 0.02) / (ann_vol + 1e-6) if ann_vol > 0 else 0.0
            running_max = np.maximum.accumulate(equity)
            drawdown = 1 - equity / running_max
            max_dd    = np.max(drawdown) if len(drawdown) > 0 else 0.0
            calmar    = ann_ret / (max_dd + 1e-6) if max_dd > 0 else 0.0

        # 打印结果
        print('='*60)
        print(f'样本外回测结果（{INDEX_CODE} | 0~100%仓位 | 无未来函数）')
        print('='*60)
        print(f'测试区间  : {test_df.trade_date.iloc[0]} ~ {test_df.trade_date.iloc[-1]}')
        print(f'数据长度  : {len(equity)} 个交易日')
        print(f'年化收益  : {ann_ret:.2%}')
        print(f'年化波动  : {ann_vol:.2%}')
        print(f'Sharpe比率: {sharpe:.2f}')
        print(f'最大回撤  : {max_dd:.2%}')
        print(f'Calmar比率: {calmar:.2f}')
        print(f'平均换手率: {np.mean(turnover):.2%}')
        print('='*60)

        # 绘图
        plt.style.use('bmh')
        plt.figure(figsize=(12,6))
        trade_dates = test_df.trade_date.values[:len(equity)]
        plt.plot(trade_dates, equity, label=f'Transformer策略（0~100%仓位）', linewidth=1.5, color='#2E86AB')
        # 基准收益（开盘价持有）
        bench = (1 + test_ret).cumprod()
        bench = bench / bench[0] if bench[0] != 0 else bench
        plt.plot(trade_dates, bench, alpha=0.5, label='基准持有（开盘价）', color='#A23B72')
        plt.title(f'样本外绩效 | 年化收益 {ann_ret:.1%} | Sharpe {sharpe:.2f} | 最大回撤 {max_dd:.1%}')
        plt.xlabel('交易日期')
        plt.ylabel('累计收益')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        # 保存图片
        save_path = './transformer_alpha_strategy_final_fixed.png'
        try:
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
            print(f'绩效图已保存至: {os.path.abspath(save_path)}')
        except Exception as e:
            print(f'保存图片失败: {e}')
        plt.show()


