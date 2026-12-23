# Offscreen screenshot of a native Windows log viewer. Read only complete log lines.
param([string]$Name,[int]$Width=1170,[int]$Size=24,[int]$Start=1,[int]$End=0,[string]$Suffix='')
Add-Type -AssemblyName System.Windows.Forms
$ev = Join-Path $PSScriptRoot "../evidence"
$lines = Get-Content -LiteralPath "$ev/$Name.log" -Encoding utf8
if (!$End) { $End = $lines.Count-1 }
$panel = [Windows.Forms.FlowLayoutPanel]::new()
$panel.FlowDirection = 'TopDown'
$panel.WrapContents = $false
$panel.BackColor = [Drawing.ColorTranslator]::FromHtml('#F1F5F8')
$panel.Padding = [Windows.Forms.Padding]::new(22,14,22,14)
$panel.Width = $Width
foreach ($index in @(0)+($Start..$End)) {
    $line = $lines[$index]
    if ([string]::IsNullOrWhiteSpace($line)) { continue }
    $control = [Windows.Forms.Label]::new()
    $control.Font = [Drawing.Font]::new('Consolas',$Size,[Drawing.FontStyle]::Regular,[Drawing.GraphicsUnit]::Pixel)
    $control.AutoSize = $true
    $control.MaximumSize = [Drawing.Size]::new(($Width-50),0)
    $control.UseMnemonic = $false
    $control.Text = $line
    if ($line.Contains('😀')) {
        $control.Font = [Drawing.Font]::new('Segoe UI Emoji',$Size,[Drawing.FontStyle]::Regular,[Drawing.GraphicsUnit]::Pixel)
    }
    $control.ForeColor = [Drawing.ColorTranslator]::FromHtml('#182F44')
    $control.Margin = [Windows.Forms.Padding]::new(0,2,0,2)
    if ($index -eq 0) {
        $control.ForeColor = [Drawing.ColorTranslator]::FromHtml('#075F60')
        $control.Margin = [Windows.Forms.Padding]::new(0,3,0,10)
    }
    $panel.Controls.Add($control)
}
$panel.Height = $panel.PreferredSize.Height + 5
$panel.CreateControl()
$bmp = [Drawing.Bitmap]::new($panel.Width,$panel.Height)
$panel.DrawToBitmap($bmp,$panel.ClientRectangle)
$bmp.Save([IO.Path]::GetFullPath("$ev/$Name$Suffix.png"),[Drawing.Imaging.ImageFormat]::Png)
$bmp.Dispose()
$panel.Dispose()
