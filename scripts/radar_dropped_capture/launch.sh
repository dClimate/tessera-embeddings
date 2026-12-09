#!/bin/bash
# launch.sh <script> <args...> : one Fargate task on the inference flow-runner task definition, no Prefect worker.
export AWS_PROFILE=global-tessera-prod AWS_REGION=us-west-2
script=$1; shift
args=$(python3 -c 'import json,sys;print(json.dumps(sys.argv[1:]))' "$@")
py="import fsspec,sys; sys.argv=['$script']+$args; exec(compile(fsspec.open('s3://global-tessera-embeddings/_radar-dropped-capture/_code/$script').open().read(),'$script','exec'))"
ov=$(python3 -c 'import json,sys;print(json.dumps({"containerOverrides":[{"name":"flow-runner","command":["python","-c",sys.argv[1]]}]}))' "$py")
aws ecs run-task --cluster global-tessera-prod --launch-type FARGATE \
  --task-definition ${TASK_DEF:-yield-tessera-inference-flow-runner-prod:5} --started-by radar-capture \
  --network-configuration 'awsvpcConfiguration={subnets=[subnet-00cece35830eb73e1],securityGroups=[sg-0d56c65be63d5c017],assignPublicIp=DISABLED}' \
  --overrides "$ov" --query 'tasks[0].taskArn' --output text
