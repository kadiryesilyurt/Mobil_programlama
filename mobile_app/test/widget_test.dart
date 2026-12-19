import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:tr_galeri_arama/core/utils/turkish_text_utils.dart';
import 'package:tr_galeri_arama/data/services/turkish_query_parser.dart';
import 'package:tr_galeri_arama/main.dart';

void main() {
  testWidgets('Ana arama ekrani ve cevrimdisi rozeti aciliyor', (
    WidgetTester tester,
  ) async {
    await tester.pumpWidget(
      const ProviderScope(child: TrGaleriAramaApp(autoLoadStats: false)),
    );
    expect(find.text('Türkçe Galeri Arama'), findsOneWidget);
    expect(find.text('Çevrimdışı'), findsOneWidget);
    expect(find.text('Galeriyi Şimdi İndeksle'), findsOneWidget);
  });

  test('Turkce kucuk harf donusumu İ->i ve I->ı kuralina uyar', () {
    expect(
      TurkishTextUtils.toLowerCaseTr('İSTANBUL IŞIKLI ÇİÇEK'),
      'istanbul ışıklı çiçek',
    );
  });

  test('TurkishQueryParser yil ve album ipuclarini ayristirir', () {
    const parser = TurkishQueryParser();
    final parsed = parser.parse('2025 sahilde koşan köpek ekran görüntüsü');
    expect(parsed.startEpochMs, isNotNull);
    expect(parsed.endEpochMs, isNotNull);
    expect(parsed.albumHint, 'Screenshots');
    expect(parsed.semanticPrompt, 'sahilde koşan köpek ekran görüntüsü');
  });
}
