import os
import shutil

checkpoint_dir = "checkpoints"
backup_dir = "checkpoints_old_bad_agent"

# Check if checkpoints exists
if os.path.exists(checkpoint_dir):
    # Rename to backup
    if os.path.exists(backup_dir):
        shutil.rmtree(backup_dir)  # Delete old backup if exists

    os.rename(checkpoint_dir, backup_dir)
    print(f"✓ Backed up {checkpoint_dir} to {backup_dir}")

# Create fresh checkpoints folder
os.makedirs(checkpoint_dir, exist_ok=True)
print(f"✓ Created fresh {checkpoint_dir} folder")
print("✓ Ready for fresh training!")