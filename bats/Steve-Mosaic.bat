set "NUMBA_CACHE_DIR=%LOCALAPPDATA%\napari_numba_cache"
if not exist "%NUMBA_CACHE_DIR%" mkdir "%NUMBA_CACHE_DIR%"
set "QT_API=pyqt5"
cmd /K ""C:\ProgramData\Anaconda3\Scripts\activate.bat" "merfishplus" &  "python" "C:\Software\Mammoth\storm_control\steve\steve.py" "C:\Users\User\Desktop\Paramaters\steve_settings_default.xml""