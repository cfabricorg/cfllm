"""Compare one Chapel projection with Core ML on Apple silicon (macOS 14.4+)."""
import argparse
import os
import sys
from pathlib import Path
import subprocess
import tempfile

# Also work with older coremltools distributions and newer protobuf runtimes.
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
from coremltools.proto import Model_pb2, FeatureTypes_pb2
import numpy as np


def vector(fields, name, size):
    feature = fields.add()
    feature.name = name
    array = feature.type.multiArrayType
    array.shape.append(size)
    array.dataType = FeatureTypes_pb2.ArrayFeatureType.FLOAT32


def projection():
    model = Model_pb2.Model()
    model.specificationVersion = 5
    vector(model.description.input, "x", 2880)
    vector(model.description.output, "y", 4096)
    layer = model.neuralNetwork.layers.add()
    layer.name = "projection"
    layer.input.append("x")
    layer.output.append("y")
    dense = layer.innerProduct
    dense.inputChannels = 2880
    dense.outputChannels = 4096
    # Match the wrapping uint32 pattern in tests/bench-apple.m.
    i = np.arange(4096 * 2880, dtype=np.uint32)
    weights = ((i * np.uint32(2654435761) >> 25).astype(np.int32) - 64) / 1024
    dense.weights.float16Value = weights.astype("<f2").tobytes()
    return model.SerializeToString()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--worker", action="store_true", help="test the background worker")
    mode.add_argument("--overlap", type=int, metavar="PORT", help="also measure a local GPT-OSS server")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parents[1])
    run = subprocess.check_call
    worker = args.worker or args.overlap is not None
    run(["make", "build/ane-project" if worker else "build/gptoss.dylib"])
    with tempfile.TemporaryDirectory(dir="build") as directory:
        root = Path(directory)
        model = root / "projection.mlmodel"
        model.write_bytes(projection())
        run(["xcrun", "coremlcompiler", "compile", model, root])
        if worker:
            port = [] if args.overlap is None else [str(args.overlap)]
            run([sys.executable, "tests/ane-project.py", model.with_suffix(".mlmodelc"), *port])
            return
        run([os.environ.get("CFABRIC", "../cfabric/cfabric"), "-c", "src/kernels/gptoss.chpl",
             "-o", root / "linear.o"])
        run(["xcrun", "clang", "-O3", "-fobjc-arc", "-framework", "Metal", "-framework",
             "Foundation", "-framework", "CoreML", "-o", root / "compare",
             "tests/bench-apple.m", root / "linear.o"])
        run([root / "compare", model.with_suffix(".mlmodelc")])


if __name__ == "__main__":
    main()
