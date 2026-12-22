FROM nginx:alpine

# Copy the frontend configuration and static assets into the Nginx image
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY index.html /usr/share/nginx/html/index.html
COPY fonts /usr/share/nginx/html/fonts
COPY samples /usr/share/nginx/html/samples