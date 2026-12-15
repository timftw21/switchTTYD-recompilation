# Embedded in ttyd. The restart helper outlives the game so the linker can replace both executables.
$ErrorActionPreference = 'Stop'

function New-ModWindow {
    Add-Type -AssemblyName PresentationFramework, PresentationCore
    $window = [Windows.Markup.XamlReader]::Parse(@'
<Window xmlns='http://schemas.microsoft.com/winfx/2006/xaml/presentation'
        Title='Paper Mache' Width='488' SizeToContent='Height' ResizeMode='CanMinimize'
        WindowStartupLocation='CenterScreen' FontFamily='Segoe UI' UseLayoutRounding='True'>
    <StackPanel Background='White'>
        <DockPanel LastChildFill='True'>
            <DockPanel.Background>
                <LinearGradientBrush StartPoint='0,0' EndPoint='1,1'>
                    <GradientStop Color='#221C46' Offset='0'/>
                    <GradientStop Color='#3B2B70' Offset='1'/>
                </LinearGradientBrush>
            </DockPanel.Background>
            <Image Name='Star' Width='56' Height='56' Margin='20,0,14,0' RenderOptions.BitmapScalingMode='HighQuality'/>
            <StackPanel Margin='0,20,16,22'>
                <TextBlock Text='Building mods' FontSize='22' FontWeight='SemiBold' Foreground='White'/>
                <TextBlock Text='The game will reopen automatically.' FontSize='14' Foreground='#DDD6FA' Margin='0,3,0,0'/>
            </StackPanel>
        </DockPanel>
        <UniformGrid Rows='1' Height='4'>
            <Rectangle Fill='#E8604C'/><Rectangle Fill='#EE93BE'/><Rectangle Fill='#F2C452'/>
            <Rectangle Fill='#6BCB77'/><Rectangle Fill='#5592E8'/><Rectangle Fill='#F39A3D'/><Rectangle Fill='#A58BD3'/>
        </UniformGrid>
        <StackPanel Margin='26,20,26,26'>
            <DockPanel Margin='0,0,0,13'>
                <TextBlock Name='Elapsed' DockPanel.Dock='Right' Text='0:00' FontSize='14' VerticalAlignment='Center'
                           Foreground='#676180' Typography.NumeralAlignment='Tabular' AutomationProperties.Name='Elapsed time'/>
                <TextBlock Name='Stage' Text='Preparing game code' FontSize='15' FontWeight='SemiBold' Foreground='#26223A'/>
            </DockPanel>
            <ProgressBar Name='Progress' Height='9' IsIndeterminate='True' BorderThickness='0'
                         Foreground='#5B45C2' Background='#E4DFF1' AutomationProperties.Name='Mod build progress'/>
        </StackPanel>
    </StackPanel>
</Window>
'@)
    try {
        $icon = [uri](Join-Path $env:TTYD_MOD_ROOT 'resources\ttyd.ico')
        $frames = [Windows.Media.Imaging.BitmapDecoder]::Create($icon, 'PreservePixelFormat', 'OnLoad').Frames
        $window.Icon = $frames[0]
        $window.FindName('Star').Source = $frames[0]
    } catch {
        $window.FindName('Star').Width = 0
    }
    return $window
}

function Update-ModProgress($window, $reader, $elapsed) {
    $window.FindName('Elapsed').Text = '{0}:{1:00}' -f [Math]::Floor($elapsed.TotalMinutes), $elapsed.Seconds
    $stage = $window.FindName('Stage')
    $bar = $window.FindName('Progress')
    # Follow the existing log from the last byte read. Ninja revises its total as it discovers dependencies.
    while ($null -ne ($line = $reader.ReadLine())) {
        switch -Regex ($line) {
            '^recompile: analysing'  { $stage.Text = 'Analyzing game code' }
            '^recompile: generating' { $stage.Text = 'Translating mod patches' }
            '^recompile: generated'  { $stage.Text = 'Preparing the build' }
            '^\[(\d+)/(\d+)\] (.+)' {
                $done = [int]$Matches[1]
                $total = [int]$Matches[2]
                if ($total -gt 0 -and $done -gt 0) {
                    $task = if ($Matches[3] -like 'Linking*') { 'Linking' } else { 'Compiling' }
                    $stage.Text = "$task  ($done of $total steps)"
                    $bar.IsIndeterminate = $false
                    $bar.Maximum = $total
                    $bar.Value = $done
                }
            }
        }
    }
}

function Show-ModProgress($build, $log, $clock) {
    $window = New-ModWindow
    $reader = [IO.StreamReader]::new([IO.File]::Open($log, 'Open', 'Read', 'ReadWrite'))
    $timer = [Windows.Threading.DispatcherTimer]::new()
    $timer.Interval = [TimeSpan]::FromMilliseconds(200)
    $timer.Add_Tick({
        try {
            if ($build.HasExited) { $window.Close(); return }
            Update-ModProgress $window $reader $clock.Elapsed
        } catch {
            $window.Close()
        }
    })
    try {
        $timer.Start()
        [void]$window.ShowDialog()
    } finally {
        $timer.Stop()
        $reader.Dispose()
    }
}

$launch = [Diagnostics.ProcessStartInfo]::new()
$launch.UseShellExecute = $false
$launch.WorkingDirectory = [Environment]::CurrentDirectory
$launch.FileName = $env:TTYD_MOD_EXE
$launch.Arguments = $env:TTYD_MOD_ARGS
Wait-Process -Id $env:TTYD_MOD_PARENT -ErrorAction SilentlyContinue
$env:TTYD_MOD_BUILD_FAILED = '1'
try {
    $reports = Join-Path $env:TTYD_MOD_ROOT 'data\local\reports'
    [void][IO.Directory]::CreateDirectory($reports)
    $log = Join-Path $reports 'mod-build.log'
    [IO.File]::WriteAllText($log, '')
    $cmd = [Diagnostics.ProcessStartInfo]::new()
    $cmd.FileName = Join-Path ([Environment]::SystemDirectory) 'cmd.exe'
    $cmd.Arguments = '/d /v:off /s /c ""%TTYD_MOD_ROOT%\Build Mods.cmd" --restart"'
    $cmd.WorkingDirectory = $env:TTYD_MOD_ROOT
    $cmd.UseShellExecute = $false
    $cmd.CreateNoWindow = $true
    $clock = [Diagnostics.Stopwatch]::StartNew()
    $build = [Diagnostics.Process]::Start($cmd)
    # Closing the progress window only hides it. The build must finish before the next launch, even if WPF fails.
    try { Show-ModProgress $build $log $clock } catch { Write-Warning $_ }
    $build.WaitForExit()
    if ($build.ExitCode -eq 0) { $env:TTYD_MOD_BUILD_FAILED = $null }
    $build.Dispose()
} finally {
    [void][Diagnostics.Process]::Start($launch)
}
