import 'dart:math' as math;
import 'dart:typed_data';

/// L2 normalizasyonu ve hizli kosinus benzerligi (nokta carpim) yardimcilari.
class VectorMath {
  const VectorMath._();

  static Float32List l2Normalize(Float32List vector) {
    double sumSq = 0.0;
    for (int i = 0; i < vector.length; i++) {
      final v = vector[i];
      sumSq += v * v;
    }
    final norm = math.sqrt(sumSq);
    if (norm < 1e-12) return vector;

    final out = Float32List(vector.length);
    final inv = 1.0 / norm;
    for (int i = 0; i < vector.length; i++) {
      out[i] = vector[i] * inv;
    }
    return out;
  }

  /// Iki L2-normalize vektor arasindaki kosinus benzerligini hesaplar.
  static double dotNormalized(Float32List a, Float32List b) {
    assert(a.length == b.length);
    double acc = 0.0;
    for (int i = 0; i < a.length; i++) {
      acc += a[i] * b[i];
    }
    return acc;
  }

  static Uint8List float32ToBytes(Float32List vector) {
    return vector.buffer.asUint8List(
      vector.offsetInBytes,
      vector.lengthInBytes,
    );
  }

  static Float32List bytesToFloat32(Uint8List bytes) {
    final copy = Uint8List.fromList(bytes);
    return copy.buffer.asFloat32List();
  }
}
