import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:tr_galeri_arama/core/config/app_config.dart';
import 'package:tr_galeri_arama/core/utils/vector_math.dart';
import 'package:tr_galeri_arama/data/datasources/gallery_data_source.dart';
import 'package:tr_galeri_arama/data/ml/image_preprocessor.dart';
import 'package:tr_galeri_arama/data/ml/turkish_wordpiece_tokenizer.dart';
import 'package:tr_galeri_arama/data/services/hybrid_ranker.dart';
import 'package:tr_galeri_arama/data/services/turkish_query_parser.dart';
import 'package:tr_galeri_arama/domain/entities/indexed_photo.dart';

void main() {
  group('Python <-> Dart TurkishWordPieceTokenizer Paritesi', () {
    late TurkishWordPieceTokenizer tokenizer;
    late List<dynamic> fixtures;

    setUpAll(() {
      final vocabContent = File('assets/models/vocab.txt').readAsStringSync();
      tokenizer = TurkishWordPieceTokenizer.fromVocabText(vocabContent);
      final fixtureJson =
          File('test/fixtures/tokenizer_parity_cases.json').readAsStringSync();
      fixtures = jsonDecode(fixtureJson) as List<dynamic>;
    });

    test('15 zorlu Turkce cumlede HuggingFace AutoTokenizer ile %100 birebir eslesir', () {
      expect(fixtures.length, 15);
      for (final item in fixtures) {
        final map = item as Map<String, dynamic>;
        final text = map['text'] as String;
        final expectedIds = (map['input_ids'] as List).cast<int>();
        final expectedMask = (map['attention_mask'] as List).cast<int>();

        final encoded = tokenizer.encode(text, maxLength: AppConfig.maxTextTokens);
        expect(
          encoded.inputIds.toList(),
          expectedIds,
          reason: 'input_ids uyusmazligi: "$text"',
        );
        expect(
          encoded.attentionMask.toList(),
          expectedMask,
          reason: 'attention_mask uyusmazligi: "$text"',
        );
      }
    });

    test('Sozluk-tabanli Turkce Deasciifier ASCII yazimlari dogru tokenlara cevirir', () {
      expect(
        tokenizer.deasciifyText('sahılde kosan kopek'),
        'sahilde koşan köpek',
      );
      expect(
        tokenizer.deasciifyText('kirmizi elbise giyen kadin'),
        'kırmızı elbise giyen kadın',
      );
      expect(
        tokenizer.deasciifyText('ekran goruntusu'),
        'ekran görüntüsü',
      );
      expect(
        tokenizer.deasciifyText('gitar calan adam'),
        'gitar çalan adam',
      );
      expect(
        tokenizer.deasciifyText('karli kayak yapan cocuk'),
        'karlı kayak yapan çocuk',
      );
      // Gecerli ASCII Turkce kelimeler bozulmaz
      expect(tokenizer.deasciifyText('kar son kurt'), 'kar son kurt');

      // Encode paritesi: ASCII yazim == Duzgun Turkce yazim token ID'leri
      final asciiEnc = tokenizer.encode('sahılde kosan kopek');
      final properEnc = tokenizer.encode('sahilde koşan köpek');
      expect(asciiEnc.inputIds.toList(), properEnc.inputIds.toList());
      expect(asciiEnc.attentionMask.toList(), properEnc.attentionMask.toList());
    });
  });

  group('VectorMath & ImagePreprocessor', () {
    test('L2 normalizasyon ve Float32 <-> Bytes donusumu kayipsiz calisir', () {
      final raw = Float32List.fromList([3.0, 4.0, 0.0, 0.0]);
      final norm = VectorMath.l2Normalize(raw);
      expect(norm[0], closeTo(0.6, 1e-5));
      expect(norm[1], closeTo(0.8, 1e-5));
      expect(VectorMath.dotNormalized(norm, norm), closeTo(1.0, 1e-5));

      final bytes = VectorMath.float32ToBytes(norm);
      final restored = VectorMath.bytesToFloat32(bytes);
      expect(restored.length, norm.length);
      expect(restored[0], closeTo(0.6, 1e-5));
      expect(restored[1], closeTo(0.8, 1e-5));
    });

    test('preprocessImageBytesToChw 256x256 [0.0, 1.0] CHW tensoru uretir', () {
      final testImg = img.Image(width: 400, height: 300);
      img.fill(testImg, color: img.ColorRgb8(255, 128, 0));
      final pngBytes = Uint8List.fromList(img.encodePng(testImg));

      final tensor = preprocessImageBytesToChw(pngBytes);
      expect(tensor, isNotNull);
      const plane = AppConfig.imageInputSize * AppConfig.imageInputSize;
      expect(tensor!.length, 3 * plane);
      // R=1.0, G~0.502, B=0.0
      expect(tensor[0], closeTo(1.0, 1e-2));
      expect(tensor[plane], closeTo(128 / 255.0, 1e-2));
      expect(tensor[2 * plane], closeTo(0.0, 1e-2));
    });
  });

  group('HybridRanker & FTS Metadata', () {
    test('Hibrit siralama semantik + EXIF yil/album + FTS5 skorlarini birlestirir', () {
      const parser = TurkishQueryParser();
      const ranker = HybridRanker();
      final query = parser.parse('2025 sahilde köpek');
      final qVec = VectorMath.l2Normalize(Float32List.fromList([1.0, 0.0, 0.0, 0.0]));

      final photoA = IndexedPhoto(
        assetId: 'a',
        filePath: '/a.jpg',
        albumName: 'Camera',
        takenAtMs: DateTime(2023, 7, 10).millisecondsSinceEpoch,
        modifiedAtMs: 0,
        width: 1000,
        height: 1000,
        modelVersion: AppConfig.modelVersion,
        embedding: VectorMath.l2Normalize(Float32List.fromList([0.90, 0.43, 0.0, 0.0])),
      );
      final photoB = IndexedPhoto(
        assetId: 'b',
        filePath: '/b.jpg',
        albumName: 'Camera',
        takenAtMs: DateTime(2025, 7, 15).millisecondsSinceEpoch,
        modifiedAtMs: 0,
        width: 1000,
        height: 1000,
        modelVersion: AppConfig.modelVersion,
        embedding: VectorMath.l2Normalize(Float32List.fromList([0.88, 0.47, 0.0, 0.0])),
      );

      final ranked = ranker.rank(
        queryEmbedding: qVec,
        parsedQuery: query,
        candidates: [photoA, photoB],
        ftsNormalizedScores: const {'b': 1.0},
      );

      // photoB 2025 + FTS eslesmesi sayesinde hafifce dusuk semantige ragmen 1. siraya cikar
      expect(ranked.first.photo.assetId, 'b');
      expect(ranked.first.exifScore, 1.0);
      expect(ranked.first.ftsScore, 1.0);
    });

    test('GalleryDataSource.buildSearchableMetadata Turkce ay, mevsim ve album uretir', () {
      final meta = GalleryDataSource.buildSearchableMetadata(
        albumName: 'Screenshots',
        takenAtMs: DateTime(2025, 8, 12).millisecondsSinceEpoch,
      );
      expect(meta, contains('ekran görüntüsü'));
      expect(meta, contains('2025'));
      expect(meta, contains('ağustos'));
      expect(meta, contains('yaz'));
    });
  });
}
