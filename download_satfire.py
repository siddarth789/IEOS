from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="kexuan1021/SatFire",
    repo_type="dataset",
    allow_patterns="Classification/**",
    local_dir="dataset/SatFire"
)

print("SatFire classification dataset downloaded successfully!")