import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import 'presentation/screens/search_screen.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const ProviderScope(child: TrGaleriAramaApp()));
}

class TrGaleriAramaApp extends StatelessWidget {
  const TrGaleriAramaApp({super.key, this.autoLoadStats = true});

  final bool autoLoadStats;

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Türkçe Galeri Arama',
      debugShowCheckedModeBanner: false,
      themeMode: ThemeMode.system,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF1E5AA8),
          brightness: Brightness.light,
        ),
        useMaterial3: true,
      ),
      darkTheme: ThemeData(
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF1E5AA8),
          brightness: Brightness.dark,
        ),
        useMaterial3: true,
      ),
      home: SearchScreen(autoLoadStats: autoLoadStats),
    );
  }
}
