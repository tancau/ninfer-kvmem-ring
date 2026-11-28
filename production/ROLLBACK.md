# P0/P1 rollback

## Stop the supervised stack

```bat
I:\Bonsai-Project\Bonsai-App\Stop-DSpine-Prod.bat
```

Verify:

```bat
py -3 -u I:\Bonsai-Project\ninfer-dspine-kvmem\production\production_supervisor.py status --config I:\Bonsai-Project\ninfer-dspine-kvmem\production\dspine-production.json
netstat -ano | findstr ":8081"
netstat -ano | findstr ":8082"
```

## Restore the pre-P0 launchers

The original files are under:

```text
I:\Bonsai-Project\backups\prod-20261129-pre-p0
```

Copy them back to `I:\Bonsai-Project\Bonsai-App` only after the supervised stack is fully stopped. The old proxy remains at:

```text
C:\Users\Administrator\AppData\Local\Temp\opencode\keepalive_proxy.py
```

## Remove the scheduled task

```bat
I:\Bonsai-Project\ninfer-dspine-kvmem\production\Uninstall-DSpine-ProdTask.bat
```

## Restore the former LAN portproxy (not recommended)

The pre-P0 rule was:

```text
192.168.2.184:8081 -> 127.0.0.1:8081
```

Restore only if a LAN client explicitly requires it and authentication is added first:

```bat
netsh interface portproxy add v4tov4 listenport=8081 listenaddress=192.168.2.184 connectport=8081 connectaddress=127.0.0.1
```
