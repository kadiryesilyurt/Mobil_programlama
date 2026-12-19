import 'dart:math' as math;
import 'dart:typed_data';

import 'package:image/image.dart' as img;

import '../../core/config/app_config.dart';

/// MobileCLIP2-S0 gorsel on-isleme (CenterCrop + Bilinear 256x256 + RGB [0.0, 1.0] CHW).
/// Isolate icinde `compute(preprocessImageBytesToChw, bytes)` ile cagrilabilir.
Float32List? preprocessImageBytesToChw(Uint8List imageBytes) {
  final decoded = img.decodeImage(imageBytes);
  if (decoded == null) return null;

  const target = AppConfig.imageInputSize;
  final oriented = img.bakeOrientation(decoded);

  // 1) Kisa kenari target boyutuna orantili olcekle, sonra merkezden kare kes
  final shortSide = math.min(oriented.width, oriented.height);
  final scale = target / shortSide;
  final resizedW = math.max(target, (oriented.width * scale).round());
  final resizedH = math.max(target, (oriented.height * scale).round());

  final resized = img.copyResize(
    oriented,
    width: resizedW,
    height: resizedH,
    interpolation: img.Interpolation.linear,
  );

  final cropX = (resized.width - target) ~/ 2;
  final cropY = (resized.height - target) ~/ 2;
  final cropped = img.copyCrop(
    resized,
    x: cropX,
    y: cropY,
    width: target,
    height: target,
  );

  // 2) CHW [1, 3, 256, 256] Float32 tensor — model_manifest.json: mean=[0,0,0], std=[1,1,1]
  const planeSize = target * target;
  final tensor = Float32List(3 * planeSize);
  const inv255 = 1.0 / 255.0;

  int idx = 0;
  for (int y = 0; y < target; y++) {
    for (int x = 0; x < target; x++) {
      final pixel = cropped.getPixel(x, y);
      tensor[idx] = pixel.r * inv255;
      tensor[planeSize + idx] = pixel.g * inv255;
      tensor[2 * planeSize + idx] = pixel.b * inv255;
      idx++;
    }
  }
  return tensor;
}
