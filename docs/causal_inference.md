# Causal Inference Profiling Module (`causal_inference`)

Module **`causal_inference`** (aliases: `causal`, `causality`, `dml`, `dowhy`) triển khai khung suy luận nhân quả lấy cảm hứng từ *Causal Factor Investing* (Marcos López de Prado) và Structural Causal Models (Judea Pearl), kết hợp 3 thư viện chuyên dụng:

- **Tigramite (`PCMCI+`)**: Khám phá đồ thị nhân quả chuỗi thời gian (Causal DAG theo độ trễ lag).
- **DoWhy**: Khung 4 bước chuẩn (*Model → Identify Backdoor → Estimate → Refute*) và kiểm định bác bỏ chống tương quan giả.
- **EconML (`CausalForestDML` / `LinearDML`)**: Ước lượng tác động nhân quả ròng (**ATE**) và tác động dị biệt theo chế độ thị trường (**CATE**) bằng Double Machine Learning (cross-fitting theo khối thời gian).

---

## 1. Mục tiêu & Giá trị Phân tích

Khác với các module đo tương quan/dự báo ($\mathbb{E}[Y \mid X]$), `causal_inference` ước lượng hiệu ứng can thiệp $\mathbb{E}[Y \mid \text{do}(X)]$ và giải quyết 3 bẫy lớn trong nghiên cứu định lượng:

1. **Confounder Bias ($X \leftarrow Z \to Y$):** Nhận diện và kiểm soát các biến gây nhiễu chung qua tiêu chuẩn *Backdoor*, tính rõ độ lệch `confounding_bias = naive_effect - ate`.
2. **Collider Bias / Berkson's Fallacy ($X \to W \leftarrow Y$):** Tự động phát hiện và **loại bỏ** các biến collider cũng như biến hệ quả sau nhãn (`outcome_descendants`) khỏi tập biến kiểm soát, đồng thời gắn cảnh báo `excluded_colliders` / `COLLIDER_RISK`.
3. **Heterogeneous Regime Effects (CATE) & Falsification:** Phân rã hiệu ứng nhân quả theo từng phân vị điều kiện thị trường (`Q1`–`Q4`) và kiểm chứng độ bền bằng 3 bài *Refutation* của DoWhy (`placebo_treatment_refuter`, `random_common_cause`, `data_subset_refuter`).

---

## 2. Cách Chạy Qua CLI

```bash
# Chạy với tự động phát hiện DAG (Tigramite PCMCI+) + CausalForestDML
uv run fldataprofiler fit datasets/feature.parquet datasets/label.csv --module causal_inference

# Chạy nhanh với alias và giới hạn số dòng
uv run fldataprofiler fit datasets/feature.parquet datasets/label.csv --module causal --limit 5000

# Chạy trên toàn bộ dữ liệu (bỏ qua downsampling mặc định 10,000 dòng)
uv run fldataprofiler fit datasets/feature.parquet datasets/label.csv --module causal_inference --full

# Tập trung vào một cột nhãn cụ thể
uv run fldataprofiler fit datasets/feature.parquet datasets/label.csv --module dowhy --target label_5m
```

---

## 3. Cấu hình trong `config.default.json` / `config.json`

Bạn có thể tinh chỉnh tham số hoặc khai báo trước đồ thị nhân quả (theory-first DAG) trong mục `modules.causal_inference`:

```json
{
  "modules": {
    "causal_inference": {
      "max_rows": 10000,
      "max_candidates": 12,
      "graph_mode": "auto",
      "tau_max": 2,
      "pc_alpha": 0.05,
      "estimator": "causal_forest_dml",
      "cv_folds": 3,
      "n_estimators": 60,
      "max_refute_candidates": 8,
      "refute_simulations": 10,
      "significance_level": 0.05,
      "max_target_classes": 3,
      "dag_edges": [],
      "confounders": [],
      "effect_modifiers": []
    }
  }
}
```

- `graph_mode`: `"auto"` (chạy Tigramite `PCMCI+` nếu `dag_edges` rỗng) hoặc `"config"` (ưu tiên `dag_edges`/`confounders` do người dùng khai báo).
- `estimator`: `"causal_forest_dml"` (ước lượng cả ATE và CATE theo regime) hoặc `"linear_dml"` (nhanh hơn).
- `dag_edges`: Danh sách cặp `["source", "destination"]` mô tả giả thuyết nhân quả từ domain knowledge.
- `effect_modifiers`: Danh sách biến điều kiện thị trường (regime) dùng để ước lượng CATE (ví dụ biến volatility).

---

## 4. Phân hạng Nhân quả (`causal_grade`)

| Hạng (`causal_grade`) | Ý nghĩa |
| :--- | :--- |
| `STRONG_CAUSAL` | ATE có ý nghĩa thống kê ($p < \alpha$, 95% CI không chứa 0) và vượt qua cả 3 kiểm định bác bỏ (Placebo, Random Common Cause, Data Subset). |
| `MODERATE_CAUSAL` | ATE có ý nghĩa thống kê và vượt qua kiểm định Placebo (hoặc chưa chạy refuter). |
| `CONFOUNDED` | Tương quan ban đầu (`naive_effect`) có ý nghĩa nhưng ATE suy giảm mạnh / mất ý nghĩa sau khi kiểm soát confounders. |
| `COLLIDER_RISK` | Biến nằm xuôi dòng từ nhãn mục tiêu ($Y \to \dots \to X$, nhân quả ngược / rủi ro collider). |
| `SPURIOUS` | Không đạt ý nghĩa nhân quả hoặc thất bại kiểm định Placebo. |

---

## 5. Danh sách Artifacts Xuất ra (`reports/causal_inference/`)

1. **`report.md`**: Báo cáo tổng hợp Markdown gồm bảng xếp hạng nhân quả, kiểm toán Confounder/Collider, bảng CATE theo regime và hình minh họa.
2. **`report.html`**: Báo cáo HTML tương tác với KPI cards, bảng kết quả và biểu đồ nhúng.
3. **`summary.json`**: Metadata lần chạy, thống kê phân hạng nhân quả và top 10 đặc trưng nhân quả.
4. **`causal_scores.csv`**: Bảng chi tiết từng cặp `(feature, target)` với `naive_effect`, `ate`, `ate_ci_low`, `ate_ci_high`, `ate_p_value`, `confounding_bias`, `cate_std`, `adjustment_set`, `excluded_colliders`, kết quả 3 refuters và `causal_grade`.
5. **`causal_dag_edges.csv`**: Danh sách các cạnh của đồ thị nhân quả (`source`, `destination`, `lag`, `partial_corr`, `p_value`, `edge_origin`).
6. **`causal_cate_regimes.csv`**: Phân rã CATE trung bình theo 4 phân vị (`Q1`–`Q4`) của biến điều kiện thị trường (`modifier_feature`).
7. **`causal_effects_comparison.png`**: Biểu đồ so sánh Naive OLS Slope vs. Causal ATE kèm khoảng tin cậy 95% (150 DPI).
8. **`causal_dag.png`**: Đồ thị nhân quả DAG tô màu phân biệt Target, Causal Feature, Confounder và Collider (150 DPI).
