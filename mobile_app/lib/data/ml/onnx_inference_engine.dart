import 'dart:typed_data';

import 'turkish_wordpiece_tokenizer.dart';

/// ONNX Runtime oturum sozlesmesi (UI thread'i bloklamamak icin Dart Isolate'de calistirilir).
/// Not: Arama aninda yalnizca [encodeTurkishText] kullanilir; ML Kit veya cevirici kullanilmaz.
abstract class OnnxInferenceEngine {
  Future<void> initialize();

  /// Arka plan on-indeksleme icin 256x256 RGB Float32 tensorunden 512-d L2-normalize vektor uretir.
  Future<Float32List> encodeImageTensor(Float32List chwRgbTensor);

  /// Arama aninda tokenize edilmis Turkce istemden 512-d L2-normalize vektor uretir.
  Future<Float32List> encodeTurkishText(TokenizedInput input);

  Future<void> dispose();
}
