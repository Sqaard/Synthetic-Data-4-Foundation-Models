"""Restore the exact saved artifacts in a clean temp folder and validate the hashes."""

from common import *
from hashlib import sha256
from zipfile import ZipFile


def restore():
    manifest = pd.read_csv(P / "manifest.csv")
    with ZipFile(P / "artifacts.zip") as z:
        assert sorted(z.namelist()) == sorted(manifest.file)
        for r in manifest.itertuples():
            assert Path(r.file).name == r.file
            b = z.read(r.file)
            assert len(b) == r.size and sha256(b).hexdigest() == r.sha256
            dst = C / r.file
            if dst.exists():
                if sha256(dst.read_bytes()).hexdigest() != r.sha256:
                    raise FileExistsError(dst)
            else:
                dst.write_bytes(b)
    print("All archive entries verified", len(manifest))
    if not (C / "rolling.npy").exists():
        from rolling import daily

        dx, x = daily()
        pd.testing.assert_frame_equal(
            dx, pd.read_csv(C / "rolling.csv"), check_dtype=False
        )
        np.save(C / "rolling.npy", x)


if __name__ == "__main__":
    restore()
