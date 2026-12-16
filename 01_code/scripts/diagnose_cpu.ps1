<# Read-only CPU sampler. No training, camera, service or security changes. #>
param(
    [ValidateRange(1,60)][int]$Samples = 6,
    [ValidateRange(1,60)][int]$IntervalSeconds = 5
)
$ErrorActionPreference = 'Stop'
$logicalCpus = [int](Get-CimInstance Win32_ComputerSystem).NumberOfLogicalProcessors
$measurements = @(for ($sampleIndex = 0; $sampleIndex -lt $Samples; $sampleIndex++) {
    $cpu = Get-CimInstance Win32_PerfFormattedData_Counters_ProcessorInformation |
        Where-Object Name -eq '_Total'
    $processes = @(Get-CimInstance Win32_PerfFormattedData_PerfProc_Process |
        Where-Object { $_.Name -notin @('_Total','Idle') } |
        Sort-Object PercentProcessorTime -Descending |
        Select-Object -First 10 Name,IDProcess,
            @{n='cpu_machine_pct';e={[math]::Round($_.PercentProcessorTime/$logicalCpus,2)}})
    [pscustomobject]@{
        time = (Get-Date).ToString('o')
        cpu_busy_pct = $cpu.PercentProcessorTime
        cpu_utility_pct = $cpu.PercentProcessorUtility
        processes = $processes
    }
    if ($sampleIndex -lt $Samples - 1) { Start-Sleep -Seconds $IntervalSeconds }
})
[pscustomobject]@{
    logical_cpus = $logicalCpus
    metric_note = 'Process CPU normalized by logical CPUs. Busy and utility are different counters; samples are observational.'
    samples = $measurements
    ai_processes = @(Get-CimInstance Win32_Process |
        Where-Object { $_.Name -match '^python(w)?\.exe$' } |
        Select-Object ProcessId,ParentProcessId,Name,CommandLine)
} | ConvertTo-Json -Depth 7