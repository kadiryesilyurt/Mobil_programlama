# Emulatorde acik olan cihaza 1.000 benzersiz Flickr30k-TR test fotografini yukler ve MediaStore taramasini tetikler.
$ErrorActionPreference = "Stop"
$adb = "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe"
$srcDir = Join-Path $PSScriptRoot "ml_pipeline\data\emulator_gallery_1000"

if (-not (Test-Path $srcDir)) {
    Write-Error "Foto klasoru bulunamadi: $srcDir"
    exit 1
}

Write-Host "1) Emulator baglantisi kontrol ediliyor..."
& $adb wait-for-device

Write-Host "2) Eski tekrarli demo klasorleri temizleniyor ve 1.000 benzersiz fotograf aktariliyor..."
& $adb shell rm -rf /sdcard/Pictures/TestGaleri /sdcard/Pictures/TestGaleri200 /sdcard/Pictures/TestGaleri1000
& $adb shell mkdir -p /sdcard/Pictures/TestGaleri1000
& $adb push "$srcDir\." /sdcard/Pictures/TestGaleri1000/

Write-Host "3) Android MediaStore galeri taramasi tetikleniyor..."
& $adb shell content call --uri content://media --method scan_volume --arg external_primary | Out-Null
Start-Sleep -Seconds 3

$count = (& $adb shell content query --uri content://media/external/images/media --projection _display_name | Select-String "Row:").Count
Write-Host "TAMAMLANDI! Emulatorde gorunen toplam galeri fotografi sayisi: $count" -ForegroundColor Green
