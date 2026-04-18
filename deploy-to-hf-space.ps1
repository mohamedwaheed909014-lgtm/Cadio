param(
    [Parameter(Mandatory = $true)]
    [string]$SpaceId
)

python C:\Users\ADMIN\mistral-openscad-chat\deploy_to_hf_space.py $SpaceId
