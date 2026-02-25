import pandas as pd

# Load CSVs
a = pd.read_csv("./mistral_7b_total/qkv_proj.csv")
b = pd.read_csv("./mistral_7b_total/attn.csv")  # not used but loaded since provided
c = pd.read_csv("./mistral_7b_total/o_proj.csv")
d = pd.read_csv("./mistral_7b_total/transformer_layer.csv")

# Extract mean_ms column
a_ms = a["mean_ms"]
c_ms = c["mean_ms"]
d_ms = d["mean_ms"]

# Compute required values (row-wise)
result = pd.DataFrame({
    "a_over_d": a_ms / d_ms,
    "c_over_d": c_ms / d_ms,
    "(a_plus_c)_over_d": (a_ms + c_ms) / d_ms,
})

# Print all results
print(result.to_string(index=False))