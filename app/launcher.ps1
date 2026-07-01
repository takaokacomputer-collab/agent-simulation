$Host.UI.RawUI.WindowTitle='App Launcher';
$folders = Get-ChildItem $PSScriptRoot -Directory; 
if ($folders.Count -eq 0) { Write-Host 'appフォルダ内にフォルダがありません'; pause; exit 1 }; 
$index = 0; 
while ($true) { 
    Clear-Host; 
    Write-Host '実行するアプリを選択してください'; 
    Write-Host '(矢印キーで選択、Enterキーで決定)';
    Write-Host ''; 
    for ($i=0; $i -lt $folders.Count; $i++) { 
        if ($i -eq $index) { 
            Write-Host ('▶ ' + $folders[$i].Name); 
        } else { 
            Write-Host ('  ' + $folders[$i].Name); 
        } 
    } 
    $key = $Host.UI.RawUI.ReadKey('NoEcho,IncludeKeyDown'); 
    switch ($key.VirtualKeyCode) { 
        38 { if ($index -gt 0) { $index-- } } 
        40 { if ($index -lt $folders.Count-1) { $index++ } } 
        13 {
            $target = Join-Path $folders[$index].FullName 'app.py'; 
            if (!(Test-Path $target)) { 
                Write-Host ''; 
                Write-Host 'app.py が見つかりません'; 
                pause; 
                exit 1; 
            };
            Clear-Host;
            Write-Host "$($folders[$index].Name) を実行しました";
            Set-Location $folders[$index].FullName; 
            & '..\..\.venv\Scripts\python.exe' -m streamlit run app.py; 
            if ($LASTEXITCODE -eq 0) { exit 0 } else { exit $LASTEXITCODE } 
        } 
    } 
}